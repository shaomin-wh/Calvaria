import os
import sys

_base = os.path.abspath(os.getenv("SKULL_PROJECT", "."))

from pathlib import Path

RESOURCE_ROOT = Path(_base)
OUTPUT_ROOT = RESOURCE_ROOT / "reproduce_run"
SOURCE_DIRS = [Path(_base + "/inputs/t1_1"), Path(_base + "/inputs/t1_2")]
MANIFEST = None

MODEL_DIR = RESOURCE_ROOT / "02_data/01_models/tissunet"
ATLAS_DIR = RESOURCE_ROOT / "02_data/03_atlas"
CPU_PYTHON = Path(os.environ.get("CPU_PYTHON", sys.executable))
GPU_PYTHON = Path(os.environ.get("GPU_PYTHON", sys.executable))

RUN_STAGE = "full"
SEGMENTATION_DIR = RESOURCE_ROOT / "02_data/10_full_segmentation"
PARCELLATION_DIR = RESOURCE_ROOT / "02_data/11_full_parcellation"
SUBJECTS = None
BATCH_SIZE = 10
CPU_WORKERS = 6
RETRY_FAILED = False

import csv
import fcntl
import json

import subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

TOOLBOX = Path(os.environ["SKULL_TOOLBOX"]) / "07_full_t1_skull_morphometry"
sys.path.insert(0, str(TOOLBOX))


def check_paths():

    paths = dict(cpu_python=CPU_PYTHON, **({"manifest": MANIFEST} if MANIFEST else {}))
    paths.update(
        dict(gpu_python=GPU_PYTHON, model=MODEL_DIR, atlas=ATLAS_DIR)
        if RUN_STAGE == "full"
        else dict(segmentation=SEGMENTATION_DIR, parcellation=PARCELLATION_DIR)
    )
    print(
        json.dumps(
            {name: dict(path=str(path), exists=path.exists()) for name, path in paths.items()},
            ensure_ascii=False,
            indent=2,
        )
    )
    assert all(path.exists() for path in paths.values()), "请检查开头配置的路径"
    assert OUTPUT_ROOT.resolve() != RESOURCE_ROOT.resolve(), "请使用独立OUTPUT_ROOT，避免覆盖生产结果"
    assert not any(
        OUTPUT_ROOT.resolve().is_relative_to(RESOURCE_ROOT / name)
        for name in ["01_code", "02_data", "03_results"]
    ), "OUTPUT_ROOT不能放在现有生产代码或数据目录内"


def protect_running_job(project=RESOURCE_ROOT):

    path = project / "03_results/01_full_cohort/pipeline.lock"
    if path.exists():
        with path.open("r") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("原全量任务仍在运行；当前未启动新的分割队列。") from None


def measure_one(row):
    from geometry import measure_existing

    return measure_existing(
        SEGMENTATION_DIR / row["eid"],
        PARCELLATION_DIR / row["eid"],
        OUTPUT_ROOT / "02_data/12_full_morphometry" / row["eid"],
        row["eid"],
    )


def main():
    check_paths()
    if "--check" in sys.argv:
        return
    protect_running_job(OUTPUT_ROOT)
    if RUN_STAGE == "full":
        protect_running_job()
    if RUN_STAGE == "metrics" and "--measure" not in sys.argv:
        subprocess.run([str(CPU_PYTHON), str(Path(__file__).resolve()), "--measure"], check=True)
        return
    from manifest import build_manifest

    manifest = MANIFEST or build_manifest(SOURCE_DIRS, OUTPUT_ROOT / "02_data/09_full_cohort_manifest")
    rows = list(csv.DictReader(manifest.open()))
    if SUBJECTS is not None:
        wanted = set(SUBJECTS)
        rows = [row for row in rows if row["eid"] in wanted]
        assert {row["eid"] for row in rows} == wanted, "部分SUBJECTS不在清单中"
    output = OUTPUT_ROOT / "02_data/09_full_cohort_manifest"
    output.mkdir(parents=True, exist_ok=True)
    selected = output / "selected.csv"
    with selected.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    environment = dict(
        os.environ, ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="4", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"
    )
    if RUN_STAGE == "full":
        command = [
            str(CPU_PYTHON),
            "-u",
            str(TOOLBOX / "pipeline.py"),
            "--root",
            str(OUTPUT_ROOT),
            "--manifest",
            str(selected),
            "--model-dir",
            str(MODEL_DIR),
            "--atlas-dir",
            str(ATLAS_DIR),
            "--cpu-python",
            str(CPU_PYTHON),
            "--gpu-python",
            str(GPU_PYTHON),
            "--batch-size",
            str(BATCH_SIZE),
            "--workers",
            str(CPU_WORKERS),
        ]
        subprocess.run(command + (["--retry-failed"] if RETRY_FAILED else []), env=environment, check=True)
    elif RUN_STAGE == "metrics":
        os.environ.update(
            {
                name: environment[name]
                for name in [
                    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                ]
            }
        )
        from tables import write_records

        results = OUTPUT_ROOT / "03_results/01_full_cohort"
        results.mkdir(parents=True, exist_ok=True)
        with (results / "pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ProcessPoolExecutor(CPU_WORKERS, mp_context=get_context("spawn")) as pool:
                payloads = list(pool.map(measure_one, rows))
            write_records(payloads, rows, results)
    else:
        raise ValueError("RUN_STAGE只能是'full'或'metrics'")


if __name__ == "__main__":
    main()
