import csv
import json
import math
from pathlib import Path

root = Path("benchmark_results/yc_literature_reward_weather_smoke")
with (root / "weather_daily.csv").open() as stream:
    weather = list(csv.DictReader(stream))
with (root / "daily.csv").open() as stream:
    steps = list(csv.DictReader(stream))
def matches(step, day):
    return all(math.isclose(float(step[key.lower()]), float(day[key]), abs_tol=1e-4)
               for key in ("SRAD", "TMAX"))
joined = []
for episode in sorted({int(row["episode"]) for row in steps}):
    rows = [row for row in steps if int(row["episode"]) == episode]
    matched_rows = rows[:-1] if rows[-1]["terminated"] == "True" else rows
    candidates = [i for i in range(len(weather) - len(rows) + 1)
                  if all(matches(row, weather[i+j]) for j, row in enumerate(matched_rows))]
    print(episode, len(rows), candidates)
    if len(candidates) != 1:
        raise RuntimeError("Weather sequence lacks a unique exact match")
    for j in range(len(matched_rows)):
        joined.append(dict(step=next(k for k, row in enumerate(steps, 1) if row is rows[j]), episode=episode, **weather[candidates[0]+j]))
with (root / "step_weather_verified.csv").open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(joined[0]))
    writer.writeheader()
    writer.writerows(joined)

