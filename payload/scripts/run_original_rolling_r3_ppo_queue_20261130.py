"""Resume the 7/14-day paired replay for PPO and R3 only."""
from pathlib import Path
import json
import subprocess
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/original_7_14_all_sites_models_10years_20261130"
SITES = ["HL", "FQ", "LC", "SY", "YC"]
METHODS = ["PPO", "R3"]
YEARS = list(range(2014, 2024))
TOTAL = len(SITES) * len(METHODS) * len(YEARS)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def completed_rows():
    rows = []
    for path in (OUT / "cases").glob("*/*/*/complete.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("method") in METHODS:
            rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["site", "method", "year"])
        assert not frame.duplicated(["site", "method", "year"]).any()
        frame.to_csv(OUT / "paired_results_r3_ppo.csv", index=False)
    return rows


def update_status(status, completed, current=None, error=None):
    priority = sum(row["year"] == 2023 for row in completed)
    payload = {
        "scope": "R3_PPO_only",
        "status": status,
        "completed": len(completed),
        "total": TOTAL,
        "priority_year": 2023,
        "priority_completed": priority,
        "priority_total": len(SITES) * len(METHODS),
        "current": current,
        "error": error,
        "time": time.time(),
    }
    write_json(OUT / "r3_ppo_queue_status.json", payload)


def main():
    tasks = [(site, method, year) for site in SITES for method in METHODS for year in YEARS]
    tasks.sort(key=lambda task: (task[2] != 2023, SITES.index(task[0]), METHODS.index(task[1]), task[2]))
    write_json(OUT / "r3_ppo_queue_order.json", {
        "scope": "R3_PPO_only",
        "priority_year": 2023,
        "tasks": [dict(site=s, method=m, year=y) for s, m, y in tasks],
    })
    completed = completed_rows()
    update_status("running", completed)
    write_json(OUT / "r3_ppo_queue_process.json", {
        "pid": __import__("os").getpid(), "started_at": time.time(), "command": "--queue"
    })

    for site, method, year in tasks:
        case = OUT / "cases" / site / method / str(year)
        if (case / "complete.json").exists():
            continue
        current = {"site": site, "method": method, "year": year}
        update_status("running", completed, current=current)
        log_path = OUT / "logs" / f"r3_ppo_{site}_{method}_{year}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-u", str(Path(__file__).with_name("run_original_rolling_multisite_20261130.py")),
                 "--pair", site, method, str(year)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
        completed = completed_rows()
        if result.returncode != 0 or not (case / "complete.json").exists():
            error = {**current, "exit_code": result.returncode, "log": str(log_path.relative_to(ROOT)),
                     "time": time.time(), "status": "technical_incomplete"}
            write_json(OUT / "r3_ppo_queue_failure.json", error)
            update_status("paused_error", completed, current=current, error=error)
            return 1
        update_status("running", completed)
        with (OUT / "r3_ppo_queue.log").open("a", encoding="utf-8") as queue_log:
            queue_log.write(f"PAIR {len(completed)}/{TOTAL} {site} {method} {year}\n")

    completed = completed_rows()
    assert len(completed) == TOTAL
    update_status("complete", completed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
