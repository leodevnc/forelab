import csv
import io
import json
import tempfile
import threading
import time
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import app


HEADERS = {"X-Forelab": "local", "Origin": "http://localhost"}
PARAMS = {"context": 32, "horizon": 8, "epochs": 1, "batch": 16, "lr": 0.0001}
RAW = ("날짜,수량\n" + "".join(
    f"{date(2026, 1, 1) + timedelta(days=i)},{i % 7}\n" for i in range(70)
)).encode()


class AppTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(
            app, RUNS=root / "runs", DEMO=root / "demo", job={"state": "idle"}
        ))
        self.client = app.app.test_client()

    def upload(self, path, raw=RAW, **fields):
        data = {"file": (io.BytesIO(raw), "매장.csv"), **fields}
        return self.client.post(path, data=data, headers=HEADERS)

    def wait_for_job(self):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            job = self.client.get("/api/job").get_json()
            if job["state"] != "running":
                return job
            time.sleep(0.02)
        self.fail("Training did not finish in time")

    def test_local_requests(self):
        status = self.client.get("/api/job")
        self.assertEqual(status.headers["Cache-Control"], "no-store")
        self.assertIn("frame-ancestors 'none'", status.headers["Content-Security-Policy"])
        self.assertEqual(self.client.get("/api/job", headers={"Host": "example.org"}).status_code, 400)
        self.assertEqual(self.client.post("/api/inspect").status_code, 403)
        foreign = {**HEADERS, "Origin": "https://example.org"}
        self.assertEqual(self.client.post("/api/inspect", headers=foreign).status_code, 403)
        self.assertEqual(self.client.delete("/api/runs/sample", headers=HEADERS).status_code, 403)

    def test_preview_without_persisting(self):
        preview = self.upload("/api/inspect").get_json()
        data = preview["data"]
        self.assertEqual((data["name"], data["sample"], data["rows"]), ("매장.csv", False, 70))
        self.assertEqual((data["time"], data["target"], data["frequency"]), ("날짜", "수량", "1 day"))
        self.assertEqual(preview["history"]["labels"][-1], "2026-03-11")
        invalid = self.upload("/api/inspect", target="missing column").get_json()
        self.assertIn("warning", invalid)
        self.assertNotIn("history", invalid)
        self.assertFalse(app.RUNS.exists())

    def test_bundled_example_matches_generator(self):
        example = app.ROOT / "example"
        raw = app.sample_csv()
        self.assertEqual((example / "data.csv").read_bytes(), raw)
        frame, data = app.dataset(raw, "visitors.csv", True, {})
        series = app.prepare(frame, data["time"], data["target"])
        data.update(frequency=series.frequency, start=series.labels[0], end=series.labels[-1])
        self.assertEqual(json.loads((example / "result.json").read_text())["data"], data)

    def test_legacy_intervals_keep_source_data_intact(self):
        uid = "a" * 32
        path = app.RUNS / uid / "result.json"
        path.parent.mkdir(parents=True)
        raw = json.dumps({
            "id": uid, "created": "2026-06-01", "params": PARAMS, "scores": {},
            "data": {"frequency": "15분", "time": "날짜", "target": "수량"},
        }, ensure_ascii=False)
        path.write_text(raw, encoding="utf8")
        expected = {"frequency": "15 minutes", "time": "날짜", "target": "수량"}
        self.assertEqual(self.client.get("/api/runs").get_json()[0]["data"], expected)
        for url in (f"/api/runs/{uid}", f"/api/runs/{uid}/download/json"):
            self.assertEqual(self.client.get(url).get_json()["data"], expected)
        self.assertEqual(path.read_text(encoding="utf8"), raw)

    def test_history_orders_experiments_completed_in_the_same_second(self):
        ids = []
        with patch("app.datetime") as clock:
            for micros in (100000, 800000):
                clock.now.return_value = datetime(2026, 6, 1, 10, 0, 0, micros)
                ids.append(self.upload("/api/runs", **PARAMS).get_json()["id"])
                self.assertEqual(self.wait_for_job()["state"], "done")
        history = self.client.get("/api/runs").get_json()
        self.assertGreater(history[0]["created"], history[1]["created"])
        self.assertEqual([run["id"] for run in history], ids[::-1])

    def test_invalid_uploads_and_settings(self):
        self.assertEqual(self.upload("/api/inspect", b"x,x\n1,2").status_code, 400)
        with patch.object(app, "MAX_SIZE", 16):
            self.assertEqual(self.upload("/api/inspect").status_code, 413)
        for fields in [
            {"target": "missing column"}, {"context": 64}, {"horizon": 0}, {"batch": 65},
            {"epochs": "1.5"}, {"lr": "nan"}, {"lr": "0.01"},
        ]:
            with self.subTest(fields=fields):
                response = self.upload("/api/runs", **{**PARAMS, **fields})
                self.assertEqual(response.status_code, 400)
                self.assertTrue(response.get_json()["error"])
        self.assertEqual(self.client.get("/api/job").get_json()["state"], "idle")
        self.assertFalse(app.RUNS.exists())

    def test_train_export_reopen_and_delete(self):
        started = self.upload("/api/runs", **PARAMS)
        self.assertEqual(started.status_code, 202)
        uid = started.get_json()["id"]
        url = f"/api/runs/{uid}"
        job = self.wait_for_job()
        self.assertEqual((job["id"], job["state"], job["percent"]), (uid, "done", 100), job)
        result = self.client.get(url).get_json()
        self.assertEqual(result["params"], PARAMS)
        self.assertEqual(result["dates"][0], "2026-03-12")
        self.assertEqual(len(result["dates"]), 8)
        for model in ["base", "tuned"]:
            actual = result["history"]["values"][-8:]
            errors = [abs(a - b) for a, b in zip(actual, result["validation"][model])]
            scores = result["scores"][model]
            self.assertAlmostEqual(scores["mae"], sum(errors) / 8)
            self.assertAlmostEqual(scores["rmse"], (sum(e**2 for e in errors) / 8) ** 0.5)
            # This holdout has one zero, which is excluded from MAPE only.
            self.assertAlmostEqual(scores["mape"], sum(e / a for e, a in zip(errors, actual) if a) * 100 / 7)
        history = self.client.get("/api/runs").get_json()
        self.assertEqual([row["id"] for row in history], [uid])
        self.assertEqual(history[0]["scores"], result["scores"])
        reopened = self.client.post("/api/inspect", headers=HEADERS, data={"source": uid}).get_json()
        self.assertEqual(reopened["data"], result["data"])

        def download(kind):
            with self.client.get(f"{url}/download/{kind}") as response:
                self.assertEqual(response.status_code, 200)
                self.assertIn("attachment", response.headers["Content-Disposition"])
                return response.get_data()

        self.assertEqual(json.loads(download("json")), result)
        self.assertEqual(download("head"), (app.RUNS / uid / "head.safetensors").read_bytes())
        rows = list(csv.reader(io.StringIO(download("csv").decode("utf-8-sig"))))
        self.assertEqual(len(rows), 17)
        self.assertEqual(rows[0], ["Period", "Time", "Actual", "Base model", "Fine-tuned", "P10", "P90"])
        self.assertEqual(rows[8][:2], ["Validation", "2026-03-11"])
        self.assertEqual(rows[9][:3], ["Future", "2026-03-12", ""])
        self.assertEqual(float(rows[9][4]), result["future"]["tuned"][0])
        self.assertEqual(self.client.delete(url, headers=HEADERS).status_code, 204)
        self.assertFalse((app.RUNS / uid).exists())
        self.assertEqual(self.client.get(url).status_code, 404)
        self.assertEqual(self.client.get("/api/runs").get_json(), [])

    def test_cancellation_removes_partial_files(self):
        staged = threading.Event()
        release = threading.Event()

        def paused_training(*args, output, progress, **kwargs):
            output.write_bytes(b"partial")
            staged.set()
            release.wait(timeout=10)
            progress(50, "Training")

        with patch("forecast.run", side_effect=paused_training):
            uid = self.upload("/api/runs", **PARAMS).get_json()["id"]
            try:
                self.assertTrue(staged.wait(timeout=10))
                conflict = self.upload("/api/runs", **PARAMS)
                self.assertEqual(conflict.status_code, 409)
            finally:
                self.client.post(f"/api/job/{uid}/cancel", headers=HEADERS)
                release.set()
                job = self.wait_for_job()
        self.assertEqual(job["state"], "cancelled")
        self.assertEqual(list(app.RUNS.glob("*")), [])
