"""Forelab — run local, single-series experiments on Chronos-Bolt Tiny."""

import argparse
import csv
from datetime import datetime
from http.client import HTTPConnection, HTTPException as ConnectionErrorHTTP
import io
import json
from pathlib import Path
import re
import shutil
import threading
import time
from uuid import uuid4
import webbrowser

from flask import Flask, Response, abort, jsonify, request, send_file
import numpy as np
from werkzeug.exceptions import HTTPException
from werkzeug.serving import make_server

from series_data import english_frequency, inspect_table, prepare, read_table, sample_csv

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "local" / "runs"
DEMO = ROOT / "example"
DEFAULTS = {"context": 96, "horizon": 24, "lr": 0.0001, "epochs": 3, "batch": 32}
MAX_SIZE = 10 * 1024 * 1024
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=MAX_SIZE + 128 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
app.json.ensure_ascii = False
lock = threading.Lock()
job = {"state": "idle"}


@app.before_request
def check_local():
    if request.method not in ("GET", "HEAD"):
        if request.headers.get("X-Forelab") != "local" or request.headers.get("Origin", request.host_url[:-1]) != request.host_url[:-1]:
            abort(403)


@app.after_request
def local_headers(response):
    response.headers["X-Forelab"] = "local"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "object-src 'none'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(ValueError)
def bad_input(exc):
    return jsonify(error=str(exc)), 400


@app.errorhandler(HTTPException)
def http_error(exc):
    message = {413: "Choose a file up to 10 MB.", 404: "Experiment not found."}
    return jsonify(error=message.get(exc.code, "Could not process the request.")), exc.code


def directory(uid):
    if uid == "sample":
        return DEMO
    if not re.fullmatch("[0-9a-f]{32}", uid):
        abort(404)
    return RUNS / uid


def read_result(uid):
    path = directory(uid) / "result.json"
    if not path.is_file():
        abort(404)
    result = json.loads(path.read_text(encoding="utf8"))
    data = result["data"]
    data["frequency"] = english_frequency(data["frequency"])
    return result


def source():
    """Persist a copy of the uploaded file only when an experiment succeeds."""
    upload = request.files.get("file")
    if upload:
        raw = upload.read(MAX_SIZE + 1)
        if len(raw) > MAX_SIZE:
            abort(413)
        filename = Path(upload.filename.replace("\\", "/")).name[:160]
        return raw, filename, False
    uid = request.form.get("source", "sample")
    if uid == "sample":
        return (DEMO / "data.csv").read_bytes(), "visitors.csv", True
    meta = read_result(uid)["data"]
    return (directory(uid) / "data.csv").read_bytes(), meta["name"], meta["sample"]


def dataset(raw, name, sample, form):
    frame = read_table(raw)
    data = inspect_table(frame)
    data.update(name=name, sample=sample)
    for key in ("time", "target"):
        if key in form:
            data[key] = form[key]
    return frame, data


def options(form, rows):
    params = {}
    limits = {"context": (16, 2048), "horizon": (1, 64), "epochs": (1, 30),
              "batch": (4, 64), "lr": (1e-6, 1e-3)}
    for key, (low, high) in limits.items():
        try:
            value = (float if key == "lr" else int)(form.get(key, DEFAULTS[key]))
            if not low <= value <= high:
                raise ValueError
            params[key] = value
        except (TypeError, ValueError):
            raise ValueError(f"Set {key} to a value between {low} and {high}.") from None
    minimum = params["context"] + params["horizon"] * 2
    if rows < minimum:
        raise ValueError(f"These settings require at least {minimum} rows. Shorten the context or forecast horizon.")
    return params


def metrics(y, estimates):
    error = np.abs(y - np.asarray(estimates))
    valid = y != 0
    return {"mae": float(error.mean()), "rmse": float(np.sqrt((error**2).mean())),
            "mape": float(np.mean(error[valid] / np.abs(y[valid])) * 100) if valid.any() else None}


def observations(series, n):
    return {"labels": series.labels[-n:], "values": series.values[-n:].tolist()}


def compute(uid, raw, data, series, params, progress):
    """Only completed runs are visible. A cancelled run never replaces a checkpoint."""
    start = time.monotonic()
    progress(1, "Preparing model")
    import forecast

    horizon = params["horizon"]
    dates = series.future(horizon)
    path = directory(uid)
    staging = path.with_name("." + uid + "-" + uuid4().hex)
    staging.mkdir(parents=True, mode=0o700)
    try:
        trained = forecast.run(series.values, **params, output=staging / "head.safetensors", progress=progress)
        scores = {key: metrics(series.values[-horizon:], trained["validation"][key]) for key in ("base", "tuned")}
        result = dict(
            id=uid, created=datetime.now().astimezone().isoformat(timespec="microseconds"),
            seconds=round(time.monotonic() - start, 2), model="amazon/chronos-bolt-tiny",
            data={**data, "frequency": series.frequency, "start": series.labels[0], "end": series.labels[-1]},
            params=params, history=observations(series, max(params["context"], 3*horizon, 72) + horizon),
            dates=dates, scores=scores, **trained,
        )
        (staging / "data.csv").write_bytes(raw)
        (staging / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        progress(99, "Saving results")
        staging.rename(path)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


class Cancelled(Exception):
    pass


def train(uid, raw, data, series, params):
    def progress(pct, message):
        with lock:
            if job.get("cancel"):
                raise Cancelled
            job.update(percent=pct, message=message)

    try:
        compute(uid, raw, data, series, params, progress)
        with lock:
            job.update(state="done", percent=100, message="Experiment complete")
    except Cancelled:
        with lock:
            job.update(state="cancelled", message="Experiment canceled.")
    except Exception as exc:
        app.logger.exception("Training failed")
        with lock:
            job.update(state="error", message=str(exc) if isinstance(exc, ValueError)
                       else "Training failed. Check the terminal for details.")


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/api/runs")
def history():
    summaries = []
    for path in RUNS.glob("*/result.json"):
        if not re.fullmatch("[0-9a-f]{32}", path.parent.name):
            continue
        result = read_result(path.parent.name)
        summaries.append({k: result[k] for k in ("id", "created", "data", "params", "scores")})
    return jsonify(sorted(summaries, key=lambda row: row["created"], reverse=True))


@app.get("/api/runs/<uid>")
def get_run(uid):
    return jsonify(read_result(uid))


@app.delete("/api/runs/<uid>")
def remove_run(uid):
    if uid == "sample":
        abort(403)
    read_result(uid)
    shutil.rmtree(directory(uid))
    return "", 204


@app.post("/api/inspect")
def inspect():
    frame, data = dataset(*source(), request.form)
    try:
        series = prepare(frame, data["time"], data["target"])
    except ValueError as exc:
        return jsonify(data=data, warning=str(exc))
    data.update(frequency=series.frequency, start=series.labels[0], end=series.labels[-1])
    return jsonify(data=data, history=observations(series, 200))


@app.post("/api/runs")
def experiment():
    raw, name, sample = source()
    frame, data = dataset(raw, name, sample, request.form)
    series = prepare(frame, data["time"], data["target"])
    params = options(request.form, len(series.values))
    with lock:
        if job["state"] == "running":
            return jsonify(error="Another experiment is running."), 409
        uid = uuid4().hex
        job.clear()
        job.update(id=uid, state="running", percent=0, message="Preparing data")
        threading.Thread(target=train, args=(uid, raw, data, series, params), daemon=True).start()
        return jsonify(job), 202


@app.get("/api/job")
def status():
    with lock:
        return jsonify(job)


@app.post("/api/job/<uid>/cancel")
def cancel(uid):
    with lock:
        if job.get("id") == uid and job["state"] == "running":
            job["cancel"] = True
        return jsonify(job)


@app.get("/api/runs/<uid>/download/<kind>")
def download(uid, kind):
    result = read_result(uid)
    path = directory(uid)
    tag = "forelab-" + uid[:8]
    if kind == "json":
        output = jsonify(result)
        output.headers["Content-Disposition"] = f'attachment; filename="{tag}-result.json"'
        return output
    if kind == "head":
        return send_file(path / "head.safetensors", as_attachment=True, download_name=tag + "-head.safetensors")
    if kind == "data" and uid == "sample":
        return send_file(path / "data.csv", as_attachment=True, download_name="visitors.csv")
    if kind != "csv":
        abort(404)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Period", "Time", "Actual", "Base model", "Fine-tuned", "P10", "P90"])
    h = result["params"]["horizon"]
    for key, label in (("validation", "Validation"), ("future", "Future")):
        block = result[key]
        obs = result["history"]
        dates = obs["labels"][-h:] if key == "validation" else result["dates"]
        actual = obs["values"][-h:] if key == "validation" else [""]*h
        for row in zip(dates, actual, block["base"], block["tuned"], block["lower"], block["upper"]):
            writer.writerow([label, *row])
    return Response("\ufeff" + buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{tag}.csv"'})


def ensure_demo():
    if not (DEMO / "result.json").exists():
        raw = sample_csv()
        frame, data = dataset(raw, "visitors.csv", True, {})
        series = prepare(frame, data["time"], data["target"])
        compute("sample", raw, data, series, DEFAULTS, lambda *_: None)


def launch(port, open_browser):
    # Opening the launcher again should reuse the running lab.
    host = "127.0.0.1"
    if open_browser and port:
        connection = HTTPConnection(host, port, timeout=1)
        try:
            connection.request("GET", "/api/job")
            if connection.getresponse().getheader("X-Forelab") == "local":
                webbrowser.open(f"http://{host}:{port}")
                return
            port = 0
        except ConnectionRefusedError:
            pass
        except (OSError, ConnectionErrorHTTP):
            port = 0
        finally:
            connection.close()
    server = make_server(host, port, app, threaded=True)
    url = f"http://{host}:{server.server_port}"
    print(f"Forelab   {url}   (Press Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--demo-only", action="store_true")
    args = parser.parse_args()
    ensure_demo()
    if not args.demo_only:
        launch(args.port, args.open)
