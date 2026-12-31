"""Read a local CSV and convert one numeric column into an ordered time series."""

import csv
import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


def sample_csv() -> bytes:
    """Hourly visitor counts for a fictional shop, reproducible across experiments."""
    dates = pd.date_range("2026-06-01", periods=720, freq="h")
    rng = np.random.default_rng(202606)
    hours = dates.hour.to_numpy()
    days = np.arange(len(dates)) // 24
    afternoon = 126 * np.exp(-0.5 * ((hours - 12.5) / 3) ** 2)
    evening = 160 * np.exp(-0.5 * ((hours - 19) / 2.35) ** 2)
    week = np.array([0.90, 0.93, 1.0, 1.02, 1.14, 1.36, 1.20])
    counts = 22 + (afternoon + evening) * (week[days % 7] + days * 0.004)
    counts += rng.normal(0, 5.5, len(dates))
    frame = pd.DataFrame({"Time": dates, "Visitors": np.rint(counts).astype(int)})
    return frame.to_csv(index=False, date_format="%Y-%m-%d %H:%M").encode("utf-8-sig")


def read_table(raw: bytes) -> pd.DataFrame:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp949")
        except UnicodeDecodeError:
            raise ValueError("Save the file as UTF-8 or CP949 and try again.") from None
    if "\x00" in text or not text.strip():
        raise ValueError("Choose a CSV or TSV file that contains data.")

    first_line = text.lstrip().partition("\n")[0]
    delimiter = "\t" if "\t" in first_line else ","
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        rows = ([cell.strip() for cell in row] for row in reader if row)
        columns = next(rows, [])
        if not columns or not all(columns) or len(set(columns)) != len(columns):
            raise ValueError("Give each column a unique name in the first row.")
        data = []
        for row in rows:
            if len(row) != len(columns):
                raise ValueError(f"Line {reader.line_num} has a different number of columns than the header.")
            data.append(row)
    except csv.Error:
        raise ValueError(f"Check the separators and quotes near line {reader.line_num}.") from None
    if not data:
        raise ValueError("Add time series data below the header.")
    return pd.DataFrame(data, columns=columns, dtype=str)


def _numbers(column: pd.Series) -> np.ndarray:
    # Only strip thousands separators from correctly grouped numbers.
    grouped = column.str.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?")
    clean = column.mask(grouped, column.str.replace(",", "", regex=False))
    return pd.to_numeric(clean, errors="coerce").to_numpy(dtype=float)


def _dates(column: pd.Series) -> pd.DatetimeIndex:
    if column.eq("").any():
        raise ValueError("The time column contains missing values.")
    # Reject row indices and partial dates that would depend on today's date.
    if not column.str.contains(r"\d{4}").all():
        raise ValueError("Include a four-digit year in the time column or select Row number.")
    fmt = "mixed"
    if column.str.fullmatch(r"\d+").all():
        fmt = {6: "%Y%m", 8: "%Y%m%d", 12: "%Y%m%d%H%M", 14: "%Y%m%d%H%M%S"}.get(
            len(column.iloc[0])
        )
        if fmt is None or not column.str.len().eq(len(column.iloc[0])).all():
            raise ValueError("Check the date format in the time column or select Row number.")
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(column, format=fmt, errors="coerce"))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Use one date format and time zone throughout the time column.") from None
    if dates.hasnans:
        raise ValueError("The time column contains missing or invalid dates.")
    return dates.tz_localize(None)


def inspect_table(df: pd.DataFrame) -> dict:
    columns = df.columns.tolist()
    sample = df.head(64)
    time_names = {"시간", "날짜", "일시", "일자", "기준일", "년월", "time", "timestamp", "datetime", "date", "ds"}
    target_names = {"값", "방문자수", "수요", "매출", "종가", "value", "target", "y", "close", "sales", "visitors"}
    names = {c: re.sub(r"[_\s]", "", c.lower()) for c in columns}
    time = ""
    if len(columns) > 1:
        # Keep an explicitly named timestamp selected even if some cells are
        # invalid. The user can then fix the timestamps or choose row order.
        time = next((c for c in columns if names[c] in time_names), "")
    if len(columns) > 1 and not time:
        for col in columns:
            if names[col] in target_names:
                continue
            try:
                _dates(sample[col])
            except ValueError:
                continue
            time = col
            break
    candidates = [c for c in columns if c != time]
    target = max(candidates, key=lambda c: (np.isfinite(_numbers(sample[c])).sum(), names[c] in target_names))
    return {
        "columns": columns,
        "rows": len(df),
        "time": time,
        "target": target,
        "preview": df.head(5).values.tolist(),
    }


def _frequency(count: int, unit: str) -> str:
    return f"{count} {unit}" if count == 1 else f"{count} {unit}s"


def english_frequency(value: str) -> str:
    """Render intervals from older saved runs without changing their source files."""
    match = re.fullmatch(r"(\d+)([가-힣]+)", value)
    if not match:
        return value
    units = {
        "행": "row", "개월": "month", "주": "week", "일": "day", "시간": "hour",
        "분": "minute", "초": "second", "밀리초": "millisecond", "나노초": "nanosecond",
    }
    unit = units.get(match[2])
    return _frequency(int(match[1]), unit) if unit else value


def _interval(dates: pd.DatetimeIndex) -> tuple[pd.DateOffset | pd.Timedelta, str]:
    months = np.diff(dates.year * 12 + dates.month)
    same_clock = (dates - dates.normalize()).nunique() == 1
    if same_clock and months[0] > 0 and (months == months[0]).all():
        count = int(months[0])
        if dates.is_month_end.all():
            return pd.offsets.MonthEnd(count), _frequency(count, "month")
        if dates.day.nunique() == 1:
            return pd.DateOffset(months=count), _frequency(count, "month")
    deltas = dates[1:] - dates[:-1]
    if deltas.nunique() != 1:
        raise ValueError("Time intervals vary. Fill in missing timestamps or select Row number.")
    delta = deltas[0]
    units = [("7D", "week"), ("1D", "day"), ("1h", "hour"), ("1min", "minute"), ("1s", "second"), ("1ms", "millisecond")]
    for unit, label in units:
        step = pd.Timedelta(unit)
        if delta % step == pd.Timedelta(0):
            return delta, _frequency(delta // step, label)
    return delta, _frequency(delta.value, "nanosecond")


@dataclass
class SeriesData:
    values: np.ndarray
    labels: list[str]
    frequency: str
    _last: pd.Timestamp | None = None
    _step: pd.DateOffset | pd.Timedelta | None = None
    _format: str = ""

    def future(self, n: int) -> list[str]:
        if self._last is None:
            return [str(len(self.values) + i) for i in range(1, n + 1)]
        try:
            future = [self._last + i * self._step for i in range(1, n + 1)]
        except (OverflowError, ValueError):
            raise ValueError("Forecast dates exceed the supported range. Select Row number.") from None
        return [d.strftime(self._format) if self._format else d.isoformat(sep=" ") for d in future]


def prepare(df: pd.DataFrame, time: str, target: str) -> SeriesData:
    if len(df) < 3:
        raise ValueError("Provide at least three rows of time series data.")
    if target not in df or (time and time not in df) or time == target:
        raise ValueError("Choose separate columns for time and target.")
    values = _numbers(df[target])
    invalid = np.flatnonzero(~np.isfinite(values))
    if invalid.size:
        raise ValueError(f"Enter a valid number in the target column at data row {invalid[0] + 1}.")
    if not time:
        return SeriesData(values, [str(i + 1) for i in range(len(df))], "1 row")
    dates = _dates(df[time])
    if dates.has_duplicates:
        raise ValueError("The time column contains duplicate timestamps. Keep one value per timestamp.")
    order = dates.argsort()
    dates = dates[order]
    step, frequency = _interval(dates)
    if dates.microsecond.any() or dates.nanosecond.any():
        fmt = ""
    elif dates.second.any():
        fmt = "%Y-%m-%d %H:%M:%S"
    elif dates.hour.any() or dates.minute.any():
        fmt = "%Y-%m-%d %H:%M"
    else:
        fmt = "%Y-%m-%d"
    labels = dates.strftime(fmt).tolist() if fmt else [d.isoformat(sep=" ") for d in dates]
    return SeriesData(values[order], labels, frequency, dates[-1], step, fmt)
