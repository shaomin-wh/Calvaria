import os

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

ROOT = Path(_base) / "reproduce_run"
WORKERS = 40
for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[name] = "1"

import argparse
import fcntl
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import time
import traceback

import pandas as pd
import sys

TOOLBOX = Path(os.environ["SKULL_TOOLBOX"]) / "08_curvature_full"
sys.path.insert(0, str(TOOLBOX))
from curvature import VERSION, SETTINGS, process, write_json


def run_one(root, eid, save_map):
    try:
        return process(root, eid, save_map)
    except Exception:
        result = dict(eid=eid, status="error", traceback=traceback.format_exc())
        folder = root / "02_data/16_full_curvature" / eid
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "error.json", result)
        return result


def collect(root):

    out = root / "03_results/02_full_curvature"
    data_root = root / "02_data/16_full_curvature"
    errors = []
    for path in sorted(data_root.glob("*/error.json")):
        data = json.loads(path.read_text())
        metrics = path.with_name("metrics.json")
        resolved = metrics.exists() and metrics.stat().st_mtime_ns > path.stat().st_mtime_ns
        errors.append(dict(eid=data["eid"], error=data["traceback"], resolved=resolved))
    failed = {r["eid"] for r in errors if not r["resolved"]}
    long, wide = [], []
    for path in sorted(data_root.glob("*/metrics.json")):
        data = json.loads(path.read_text())
        if data["eid"] in failed:
            continue
        row = dict(
            eid=data["eid"],
            curvature_status="done",
            curvature_source_unusable=data["source_unusable"],
            curvature_quality_flags=";".join(data["quality_flags"]),
            curvature_seconds=data["seconds"],
        )
        for region in data["rows"]:
            long.append(dict(eid=data["eid"], **region))
            row.update({region["region"] + "_" + k: v for k, v in region.items() if k != "region"})
        wide.append(row)
    wide.extend(dict(eid=eid, curvature_status="error") for eid in sorted(failed))
    table = pd.DataFrame(wide) if wide else pd.DataFrame(columns=["eid", "curvature_status"])
    base = pd.read_csv(
        root / "03_results/01_full_cohort/morphometry_all_subjects.csv", dtype={"eid": str}, low_memory=False
    )
    table = base[["eid"]].merge(table, on="eid", how="left", validate="one_to_one")
    table["curvature_status"] = table.curvature_status.fillna("not_processed")
    outputs = {
        "curvature_all_subjects.csv": table,
        "curvature_regions_long.csv": pd.DataFrame(long),
        "morphometry_with_curvature.csv": base.merge(table, on="eid", validate="one_to_one"),
        "errors.csv": pd.DataFrame(errors, columns=["eid", "error", "resolved"]),
    }
    for name, frame in outputs.items():
        temporary = out / (name + ".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(out / name)
    return int(table.curvature_status.eq("done").sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--save-map", action="store_true", help="仅QC时保留逐面片曲率；全量默认只留标量")
    parser.add_argument("--collect", action="store_true", help="只重新汇总已完成的结果")
    args = parser.parse_args()
    out = args.root / "03_results/02_full_curvature"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.collect:
        print("已汇总", collect(args.root), flush=True)
        return
    table = pd.read_csv(
        args.root / "03_results/01_full_cohort/morphometry_all_subjects.csv",
        dtype={"eid": str},
        low_memory=False,
    )
    eids = args.subjects or table.loc[table.status == "done", "eid"].tolist()
    assert set(eids).issubset(set(table.loc[table.status == "done", "eid"]))
    write_json(
        out / "run_config.json",
        dict(
            root=str(args.root),
            workers=args.workers,
            version=VERSION,
            settings=SETTINGS,
            subjects=len(eids),
            save_map=args.save_map,
            selected_subjects=args.subjects,
            started=datetime.now().astimezone().isoformat(),
        ),
    )
    started = time.perf_counter()
    success, error = 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_one, args.root, eid, args.save_map): eid for eid in eids}
        for job in as_completed(jobs):
            result = job.result()
            success += result["status"] == "done"
            error += result["status"] == "error"
            state = dict(
                status="running",
                target=len(eids),
                completed=success,
                errors=error,
                last_eid=result["eid"],
                elapsed_seconds=round(time.perf_counter() - started, 1),
                updated=datetime.now().astimezone().isoformat(),
            )
            write_json(out / "state.json", state)
            print(
                state["updated"],
                result["eid"],
                result["status"],
                success,
                error,
                result.get("seconds", ""),
                flush=True,
            )
            if (success + error) % 1000 == 0:
                print("阶段汇总已完成曲率", collect(args.root), flush=True)
    total = collect(args.root)
    state.update(status="completed", total_archived=total)
    write_json(out / "state.json", state)


if __name__ == "__main__":
    main()
