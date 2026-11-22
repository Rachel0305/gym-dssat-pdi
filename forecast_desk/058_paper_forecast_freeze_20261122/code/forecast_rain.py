"""Strict seven-day perfect-hindcast rainfall features for R3."""
from datetime import date, datetime, timedelta
from pathlib import Path
import math


def read_rain_records(paths):
    records = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if len(line) < 7 or not line[:7].isdigit():
                continue
            values = line[7:].split()
            if len(values) < 4:
                raise ValueError(f"Malformed WTH row in {path}: {line}")
            yrdoy = int(line[:7])
            year, doy = divmod(yrdoy, 1000)
            day = datetime.strptime(f"{year}{doy:03d}", "%Y%j").date()
            rain = float(values[3])
            if not math.isfinite(rain) or rain < 0 or rain == -99:
                raise ValueError(f"Invalid rainfall for {day} in {path}")
            if day in records:
                raise ValueError(f"Duplicate WTH date {day}")
            records[day] = rain
    if not records:
        raise ValueError("No WTH rainfall records")
    return records


def read_wth_rows(paths):
    """Read all four weather fields; reject missing values in any daily row."""
    records = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            if len(line) < 7 or not line[:7].isdigit():
                continue
            fields = line[:7], *line[7:].split()
            if len(fields) < 5:
                raise ValueError(f"Malformed WTH row in {path}: {line}")
            yrdoy = int(fields[0]); year, doy = divmod(yrdoy, 1000)
            day = datetime.strptime(f"{year}{doy:03d}", "%Y%j").date()
            vals = tuple(map(float, fields[1:5]))
            if not all(math.isfinite(v) and v != -99 for v in vals):
                raise ValueError(f"Missing/nonfinite WTH weather on {day} in {path}")
            if day in records:
                raise ValueError(f"Duplicate WTH date {day}")
            records[day] = {"srad": vals[0], "tmax": vals[1], "tmin": vals[2], "rain": vals[3]}
    return records


def window_after_last_observed(last_observed, records):
    """Return rainfall on O+1..O+7; missing days raise, never become dry days."""
    if isinstance(last_observed, str):
        last_observed = date.fromisoformat(last_observed)
    days = [last_observed + timedelta(days=i) for i in range(1, 8)]
    missing = [day.isoformat() for day in days if day not in records]
    if missing:
        raise ValueError(f"Incomplete seven-day hindcast after {last_observed}: {missing}")
    return [(day, records[day]) for day in days]


def window_for_decision_state(state, records, actual_rain_field="rain"):
    """Check live pre-action DSSAT date/state and return forecast plus dates.

    DSSAT's state calendar names the weather day that the next action will
    advance. Its raw weather fields must match the previous, last-observed day.
    """
    from datetime import datetime
    if not isinstance(state, dict) or "yrdoy" not in state:
        raise ValueError("Pre-action DSSAT state has no yrdoy")
    code = int(state["yrdoy"])
    decision_day = datetime.strptime(f"{code // 1000}{code % 1000:03d}", "%Y%j").date()
    last_observed = decision_day - timedelta(days=1)
    if last_observed not in records:
        raise ValueError(f"Missing last-observed WTH date {last_observed}")
    if actual_rain_field not in state or abs(float(state[actual_rain_field]) - records[last_observed]) > 1e-4:
        raise ValueError("Pre-action DSSAT rain does not match last-observed WTH day")
    window = window_after_last_observed(last_observed, records)
    if window[0][0] != decision_day:
        raise ValueError("Forecast window does not start on action/push weather date")
    return last_observed, decision_day, window


