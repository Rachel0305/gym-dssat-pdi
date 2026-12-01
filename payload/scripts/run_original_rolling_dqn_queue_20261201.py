"""Run missing DQN 7/14-day paired replays; reuse completed case files."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/original_7_14_all_sites_models_10years_20261130"
SITES = ["HL", "FQ", "LC", "SY", "YC"]
METHOD = "DQN"
YEARS = list(range(2014, 2024))
TOTAL = len(SITES) * len(YEARS)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def completed_rows():
    rows = []
    for path in (OUT / "cases").glob("*/*/*/complete.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("method") == METHOD:
            rows.append(row)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values(["site", "year"])
        assert not frame.duplicated(["site", "year"]).any()
        frame.to_csv(OUT / "paired_results_dqn.csv", index=False)
    return rows


def update_status(status, completed, reused, current=None, error=None):
    priority = sum(row["year"] == 2023 for row in completed)
    write_json(OUT / "dqn_queue_status.json", {
        "scope": "DQN_only_skip_existing_complete_pairs",
        "status": status,
        "completed": len(completed),
        "total": TOTAL,
        "reused_preexisting": reused,
        "newly_replayed": max(0, len(completed) - reused),
        "priority_year": 2023,
        "priority_completed": priority,
        "priority_total": len(SITES),
        "current": current,
        "error": error,
        "time": time.time(),
    })


def main():
    tasks = [(site, year) for site in SITES for year in YEARS]
    tasks.sort(key=lambda task: (task[1] != 2023, SITES.index(task[0]), task[1]))
    write_json(OUT / "dqn_queue_order.json", {
        "scope": "DQN_only_skip_existing_complete_pairs",
        "priority_year": 2023,
        "tasks": [dict(site=site, method=METHOD, year=year) for site, year in tasks],
    })
    completed = completed_rows()
    assert all(row["method"] == METHOD for row in completed)
    reused = len(completed)
    assert reused == 14, f"Expected the 14 already-complete DQN pairs; found {reused}"
    update_status("running", completed, reused)
    write_json(OUT / "dqn_queue_process.json", {
        "pid": os.getpid(), "started_at": time.time(), "command": "--queue"
    })

    for site, year in tasks:
        case = OUT / "cases" / site / METHOD / str(year)
        if (case / "complete.json").exists():
            continue
        current = {"site": site, "method": METHOD, "year": year}
        update_status("running", completed, reused, current=current)
        log_path = OUT / "logs" / f"dqn_{site}_{year}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-u", str(Path(__file__).with_name("run_original_rolling_multisite_20261130.py")),
                 "--pair", site, METHOD, str(year)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
        completed = completed_rows()
        if result.returncode != 0 or not (case / "complete.json").exists():
            error = {**current, "exit_code": result.returncode,
                     "log": str(log_path.relative_to(ROOT)), "time": time.time(),
                     "status": "technical_incomplete"}
            write_json(OUT / "dqn_queue_failure.json", error)
            update_status("paused_error", completed, reused, current=current, error=error)
            return 1
        update_status("running", completed, reused)
        with (OUT / "dqn_queue.log").open("a", encoding="utf-8") as queue_log:
            queue_log.write(f"PAIR {len(completed)}/{TOTAL} {site} {METHOD} {year}\n")

    completed = completed_rows()
    assert len(completed) == TOTAL
    update_status("complete", completed, reused)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
