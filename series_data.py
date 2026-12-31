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
    frame = pd.DataFrame({"시간": dates, "방문자 수": np.rint(counts).astype(int)})
    return frame.to_csv(index=False, date_format="%Y-%m-%d %H:%M").encode("utf-8-sig")


def read_table(raw: bytes) -> pd.DataFrame:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp949")
        except UnicodeDecodeError:
            raise ValueError("CSV를 UTF-8 또는 CP949 형식으로 저장한 뒤 다시 선택하세요.") from None
    if "\x00" in text or not text.strip():
        raise ValueError("내용이 있는 CSV 또는 TSV 파일을 선택하세요.")

    first_line = text.lstrip().partition("\n")[0]
    delimiter = "\t" if "\t" in first_line else ","
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        rows = ([cell.strip() for cell in row] for row in reader if row)
        columns = next(rows, [])
        if not columns or not all(columns) or len(set(columns)) != len(columns):
            raise ValueError("첫 행의 열 이름을 비어 있거나 중복된 곳 없이 입력하세요.")
        data = []
        for row in rows:
            if len(row) != len(columns):
                raise ValueError(f"{reader.line_num}번째 줄의 열 개수가 첫 행과 다릅니다.")
            data.append(row)
    except csv.Error:
        raise ValueError(f"{reader.line_num}번째 줄 근처의 구분자와 따옴표를 확인하세요.") from None
    if not data:
        raise ValueError("열 이름 아래에 시계열 데이터를 추가하세요.")
    return pd.DataFrame(data, columns=columns, dtype=str)


def _numbers(column: pd.Series) -> np.ndarray:
    # Only strip thousands separators from correctly grouped numbers.
    grouped = column.str.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?")
    clean = column.mask(grouped, column.str.replace(",", "", regex=False))
    return pd.to_numeric(clean, errors="coerce").to_numpy(dtype=float)


def _dates(column: pd.Series) -> pd.DatetimeIndex:
    if column.eq("").any():
        raise ValueError("시간 열에 비어 있는 값이 있습니다.")
    # Reject row indices and partial dates that would depend on today's date.
    if not column.str.contains(r"\d{4}").all():
        raise ValueError("시간 열에 연도를 포함한 날짜를 입력하거나 행 번호를 선택하세요.")
    fmt = "mixed"
    if column.str.fullmatch(r"\d+").all():
        fmt = {6: "%Y%m", 8: "%Y%m%d", 12: "%Y%m%d%H%M", 14: "%Y%m%d%H%M%S"}.get(
            len(column.iloc[0])
        )
        if fmt is None or not column.str.len().eq(len(column.iloc[0])).all():
            raise ValueError("시간 열의 날짜 형식을 확인하거나 행 번호를 선택하세요.")
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(column, format=fmt, errors="coerce"))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("시간 열의 날짜 형식과 시간대를 통일하세요.") from None
    if dates.hasnans:
        raise ValueError("시간 열에 비어 있거나 읽을 수 없는 날짜가 있습니다.")
    return dates.tz_localize(None)


def inspect_table(df: pd.DataFrame) -> dict:
    columns = df.columns.tolist()
    sample = df.head(64)
    time_names = {"시간", "날짜", "일시", "일자", "기준일", "년월", "time", "timestamp", "datetime", "date", "ds"}
    target_names = {"값", "방문자수", "수요", "매출", "종가", "value", "target", "y", "close", "sales"}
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


def _interval(dates: pd.DatetimeIndex) -> tuple[pd.DateOffset | pd.Timedelta, str]:
    months = np.diff(dates.year * 12 + dates.month)
    same_clock = (dates - dates.normalize()).nunique() == 1
    if same_clock and months[0] > 0 and (months == months[0]).all():
        count = int(months[0])
        if dates.is_month_end.all():
            return pd.offsets.MonthEnd(count), f"{count}개월"
        if dates.day.nunique() == 1:
            return pd.DateOffset(months=count), f"{count}개월"
    deltas = dates[1:] - dates[:-1]
    if deltas.nunique() != 1:
        raise ValueError("시간 간격이 일정하지 않습니다. 누락된 시점을 채우거나 행 번호를 선택하세요.")
    delta = deltas[0]
    units = [("7D", "주"), ("1D", "일"), ("1h", "시간"), ("1min", "분"), ("1s", "초"), ("1ms", "밀리초")]
    for unit, label in units:
        step = pd.Timedelta(unit)
        if delta % step == pd.Timedelta(0):
            return delta, f"{delta // step}{label}"
    return delta, f"{delta.value}나노초"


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
            raise ValueError("예측 시점이 날짜 범위를 벗어납니다. 행 번호를 선택하세요.") from None
        return [d.strftime(self._format) if self._format else d.isoformat(sep=" ") for d in future]


def prepare(df: pd.DataFrame, time: str, target: str) -> SeriesData:
    if len(df) < 3:
        raise ValueError("시계열 데이터가 3행 이상 필요합니다.")
    if target not in df or (time and time not in df) or time == target:
        raise ValueError("시간 열과 예측할 값의 열을 올바르게 선택하세요.")
    values = _numbers(df[target])
    invalid = np.flatnonzero(~np.isfinite(values))
    if invalid.size:
        raise ValueError(f"예측 열의 {invalid[0] + 1}번째 값이 비어 있거나 유효한 숫자가 아닙니다.")
    if not time:
        return SeriesData(values, [str(i + 1) for i in range(len(df))], "1행")
    dates = _dates(df[time])
    if dates.has_duplicates:
        raise ValueError("시간 열에 중복된 시점이 있습니다. 시점마다 하나의 값만 남기세요.")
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
