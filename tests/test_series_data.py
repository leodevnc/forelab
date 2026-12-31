import json
import unittest

import numpy as np

from series_data import inspect_table, prepare, read_table, sample_csv


def dated(times):
    rows = "\n".join(f"{t},{i}" for i, t in enumerate(times))
    return prepare(read_table(("time,value\n" + rows).encode()), "time", "value")


class SeriesDataTests(unittest.TestCase):
    def test_sample_and_preview(self):
        content = sample_csv()
        self.assertEqual(content, sample_csv())
        table = read_table(content)
        info = inspect_table(table)
        self.assertEqual(info["columns"], ["Time", "Visitors"])
        self.assertEqual(info["rows"], 720)
        self.assertEqual(len(info["preview"]), 5)
        self.assertIsInstance(info["preview"][0][1], str)
        json.dumps(info, allow_nan=False)
        data = prepare(table, info["time"], info["target"])
        self.assertEqual(data.frequency, "1 hour")
        self.assertEqual(data.labels[0], "2026-06-01 00:00")
        self.assertEqual(data.labels[-1], "2026-06-30 23:00")
        self.assertEqual(data.future(2), ["2026-07-01 00:00", "2026-07-01 01:00"])
        self.assertTrue(np.all(data.values > 0))
        self.assertEqual(data.values.shape, (720,))

    def test_cp949_tab_separated_and_ordering(self):
        raw = "날짜\t지역\t매출\n2024-03-01\t서울\t3,000\n2024-02-29\t서울\t2000\n2024-02-28\t서울\t1,000.50"
        table = read_table(raw.encode("cp949"))
        info = inspect_table(table)
        self.assertEqual(info["time"], "날짜")
        self.assertEqual(info["target"], "매출")
        data = prepare(table, "날짜", "매출")
        np.testing.assert_array_equal(data.values, [1000.5, 2000, 3000])
        self.assertEqual(data.frequency, "1 day")
        self.assertEqual(data.future(1), ["2024-03-02"])

    def test_row_numbers_and_quotes(self):
        table = read_table(b'value\n"1,234"\n-3.5\n1.0e2\n')
        self.assertEqual(inspect_table(table)["time"], "")
        result = prepare(table, "", "value")
        np.testing.assert_array_equal(result.values, [1234, -3.5, 100])
        self.assertEqual(result.frequency, "1 row")
        self.assertEqual(result.labels, ["1", "2", "3"])
        self.assertEqual(result.future(2), ["4", "5"])

    def test_calendar_intervals(self):
        cases = [
            (["202401", "202402", "202403"], "1 month", ["2024-04-01", "2024-05-01"]),
            (["20231130", "20231231", "20240131"], "1 month", ["2024-02-29", "2024-03-31"]),
            (["2024-11-30", "2024-12-30", "2025-01-30"], "1 month", ["2025-02-28", "2025-03-30"]),
            (["2024-03-01", "2024-03-08", "2024-03-15"], "1 week", ["2024-03-22", "2024-03-29"]),
            (["2024-03-01 23:15", "2024-03-01 23:30", "2024-03-01 23:45"], "15 minutes",
             ["2024-03-02 00:00", "2024-03-02 00:15"]),
        ]
        for times, frequency, future in cases:
            with self.subTest(times=times):
                data = dated(times)
                self.assertEqual(data.frequency, frequency)
                self.assertEqual(data.future(2), future)

    def test_missing_invalid_and_duplicate_timestamps(self):
        table = read_table(b"date,value\n2025-01-01,1\n,2\n2025-01-03,3")
        self.assertEqual(inspect_table(table)["time"], "date")
        for stamp in ["", "tomorrow", "2025-02-29", "2025-02-28"]:
            with self.subTest(stamp=stamp), self.assertRaisesRegex(ValueError, "time column"):
                dated(["2025-02-27", "2025-02-28", stamp])
        with self.assertRaisesRegex(ValueError, "Row number"):
            dated(["2025-01-01", "2025-01-02", "2025-01-04"])

    def test_non_numeric_targets(self):
        for value in ["", "nan", "missing", "1e500", "-inf", '"1,23"']:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "number"):
                prepare(read_table(f"id,value\n1,1\n2,2\n3,{value}".encode()), "", "value")

    def test_input_errors(self):
        for raw in [b"", b"x,y\n", b"x,x\n1,2", b",y\n1,2", b"x,y\n1,2,3", b'v\n"1', b"\x00"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                read_table(raw)
        with self.assertRaises(ValueError):
            prepare(read_table(b"a\n1\n2"), "", "a")
        for time, target in [("a", "a"), ("missing", "a"), ("", "bad")]:
            with self.subTest(time=time, target=target), self.assertRaises(ValueError):
                prepare(read_table(b"a\n1\n2\n3"), time, target)
