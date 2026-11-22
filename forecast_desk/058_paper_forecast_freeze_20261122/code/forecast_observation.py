"""Append seven strict historical rainfall hindcast values to the LC observation."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from forecast_rain import read_wth_rows, window_after_last_observed

FEATURE_NAMES = tuple(f"rain_forecast_d{i}_mm" for i in range(1, 8))
BASE_DIM = 26
FORECAST_DIM = 7
ENHANCED_DIM = BASE_DIM + FORECAST_DIM


def load_lc_weather(input_root: Path) -> dict[date, dict[str, float]]:
    """Read only 2005–2023 LC annual WTH files; reject duplicates and bad rows."""
    paths = [input_root / f"CNLC{year % 100:02d}01.WTH" for year in range(2005, 2024)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing annual LC WTH inputs: " + ", ".join(missing))
    rows = read_wth_rows(paths)
    expected = date(2005, 1, 1)
    end = date(2023, 12, 31)
    cursor = expected
    while cursor <= end:
        if cursor not in rows:
            raise ValueError(f"Gap in LC hindcast WTH calendar at {cursor}")
        cursor += timedelta(days=1)
    if len(rows) != 6939:
        raise ValueError(f"Expected 6939 LC WTH daily rows, got {len(rows)}")
    return rows


def planting_date_from_env(env, fallback: str) -> date:
    raw = getattr(env, "planting_date", fallback)
    if isinstance(raw, date):
        return raw
    return date.fromisoformat(str(raw)[:10])


class SevenDayRainObservation(gym.Env):
    """Forecast features affect policy observations only; underlying DSSAT is untouched."""

    def __init__(self, env, weather: dict[date, dict[str, float]], planting_date: str):
        super().__init__()
        self.env = env
        self.weather = weather
        self.planting_date = date.fromisoformat(str(planting_date)[:10])
        self.action_space = env.action_space
        self.metadata = getattr(env, "metadata", {})
        base = env.observation_space
        low = np.asarray(base.low, dtype=np.float32).reshape(-1)
        high = np.asarray(base.high, dtype=np.float32).reshape(-1)
        if low.size != BASE_DIM or high.size != BASE_DIM:
            raise ValueError(f"R3 base observation must be {BASE_DIM}D; got {low.size}/{high.size}")
        self.observation_space = spaces.Box(
            low=np.concatenate([low, np.zeros(FORECAST_DIM, dtype=np.float32)]),
            high=np.concatenate([high, np.full(FORECAST_DIM, 1000.0, dtype=np.float32)]),
            dtype=np.float32,
        )
        self.last_observed_date: date | None = None
        self.decision_date: date | None = None
        self.forecast_dates: list[date] = []
        self.forecast_rain_mm: list[float] = []

    def _calendar_state(self, info: dict | None = None) -> dict:
        state = dict(getattr(self.env, "last_obs_dict", {}) or {})
        if isinstance(info, dict):
            state.update(info)
        return state

    def _augment(self, obs, info=None) -> np.ndarray:
        base = np.asarray(obs, dtype=np.float32).reshape(-1)
        if base.size != BASE_DIM:
            raise ValueError(f"Expected {BASE_DIM} base observation values, got {base.size}")
        state = self._calendar_state(info)
        if "yrdoy" in state:
            code = int(float(state["yrdoy"]))
            decision = datetime.strptime(f"{code // 1000}{code % 1000:03d}", "%Y%j").date()
        else:
            dap = float(state.get("dap", 1.0))
            if not math.isfinite(dap) or dap < 1:
                raise ValueError(f"Invalid pre-action DSSAT DAP: {dap}")
            decision = self.planting_date + timedelta(days=int(round(dap)) - 1)
        last_observed = decision - timedelta(days=1)
        window = window_after_last_observed(last_observed, self.weather)
        dates = [day for day, _ in window]
        rain = np.asarray([float(value["rain"]) for _, value in window], dtype=np.float32)
        if rain.shape != (7,) or not np.isfinite(rain).all() or (rain < 0).any():
            raise ValueError(f"Invalid seven-day rainfall feature window after {last_observed}")
        observed_rain = state.get("rain")
        if observed_rain is not None and math.isfinite(float(observed_rain)):
            expected = self.weather.get(last_observed, {}).get("rain")
            if expected is None or abs(float(observed_rain) - float(expected)) > 1e-4:
                raise ValueError(
                    f"Pre-action observed rain/date mismatch: state={observed_rain}, "
                    f"{last_observed} WTH={expected}"
                )
        if dates[0] != decision or dates[-1] != last_observed + timedelta(days=7):
            raise ValueError("Forecast window must equal decision date through decision date + 6")
        self.last_observed_date = last_observed
        self.decision_date = decision
        self.forecast_dates = dates
        self.forecast_rain_mm = rain.astype(float).tolist()
        enhanced = np.concatenate([base, rain]).astype(np.float32)
        if enhanced.shape != (ENHANCED_DIM,) or not np.isfinite(enhanced).all():
            raise ValueError("Enhanced forecast observation violates 32D finite contract")
        return enhanced

    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        return self._augment(obs, info), dict(info or {})

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs, info), reward, terminated, truncated, dict(info or {})

    def action_masks(self):
        return self.env.action_masks()

    @property
    def last_action_info(self):
        return dict(getattr(self.env, "last_action_info", {}) or {})

    def close(self):
        return self.env.close()

    def render(self):
        return self.env.render()

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.env, name)


def wrap_make_env(original_make_env, input_root: Path, weather: dict[date, dict[str, float]]):
    def make_env(config, env_config, station, year, seed, run_tag, evaluation=False):
        if str(station) != "LCA":
            raise ValueError(f"Task 005 is LC-only; refusing station {station}")
        base_env = original_make_env(config, env_config, station, year, seed, run_tag, evaluation=evaluation)
        station_rows = env_config["observed_years"][str(station)]
        year_row = next(item for item in station_rows if int(item["year"]) == int(year))
        return SevenDayRainObservation(base_env, weather, year_row["planting_date"])
    return make_env

