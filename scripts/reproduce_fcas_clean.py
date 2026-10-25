"""Replay the frozen FCAS milestone in a separate checkout directory and venv.

No saved model/checkpoint/selection/controller output is copied. Processed market
observations are copied; raw archives are shared read-only for checksum auditing.
"""

from pathlib import Path
import argparse
import json
import shutil
import subprocess
import tarfile
import io
import os

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="/tmp/solar-v3-repro/replay")
    parser.add_argument("--python", default="/tmp/solar-v3-repro/venv/bin/python")
    args = parser.parse_args()
    target = Path(args.directory).resolve()
    report = ROOT / "reports/v3_reproducibility"
    report.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError(
            "Use a new empty replay directory; never overwrite an earlier replay"
        )
    target.mkdir(parents=True)
    blob = subprocess.check_output(
        [
            "git",
            "archive",
            "15ae127",
            "src",
            "scripts",
            "tests",
            "configs",
            "pyproject.toml",
        ],
        cwd=ROOT,
    )
    with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
        archive.extractall(target, filter="data")
    c = json.loads((target / "configs/fcas.json").read_text())
    for w in c["windows"]:
        source = ROOT / "data/expanded" / w["name"]
        dest = target / "data/expanded" / w["name"]
        dest.mkdir(parents=True)
        for path in source.iterdir():
            if path.is_file():
                shutil.copy2(path, dest / path.name)
    (target / "data/raw").symlink_to(ROOT / "data/raw", target_is_directory=True)
    # Legacy reports are needed only by the overlap audit, not training/selection.
    for name in [
        "study_metrics.csv",
        "uncertainty/metrics.csv",
        "calibration/metrics.csv",
        "decision_focus/metrics.csv",
    ]:
        dest = target / "reports" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "reports" / name, dest)
    env = dict(os.environ, PYTHONPATH=str(target / "src"), PYTHONNOUSERSITE="1")
    commands = [
        [args.python, "-m", "pytest", "-q"],
        [args.python, "scripts/run_fcas.py"],
        [args.python, "scripts/diagnose_fcas_solver.py"],
        [args.python, "scripts/verify_fcas.py"],
    ]
    for i, command in enumerate(commands):
        with (report / f"command_{i}.log").open("w") as log:
            result = subprocess.run(
                command, cwd=target, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        if result.returncode:
            raise RuntimeError(f"Replay command {i} failed; inspect saved log")
        print("COMPLETED", command, flush=True)
    for path in (target / "reports/fcas").glob("*"):
        if path.is_file() and path.suffix in [".json", ".csv"]:
            shutil.copy2(path, report / ("replay_" + path.name))
    import numpy as np
    import pandas as pd

    original = ROOT / "reports/fcas"
    replay = target / "reports/fcas"
    assert json.loads((original / "selected.json").read_text()) == json.loads(
        (replay / "selected.json").read_text()
    )
    details = []
    for w in c["windows"]:
        for source in (original / w["name"]).glob("*_trajectory.csv"):
            actual = pd.read_csv(replay / w["name"] / source.name)
            expected = pd.read_csv(source)
            columns = [
                k
                for k in expected.columns
                if k not in ["timestamp", "solve_seconds", "mip_gap"]
            ]
            delta = np.abs(actual[columns].to_numpy() - expected[columns].to_numpy())
            np.testing.assert_allclose(
                actual[columns], expected[columns], atol=2e-5, rtol=1e-9
            )
            details.append(
                dict(
                    window=w["name"],
                    file=source.name,
                    rows=len(actual),
                    max_absolute_difference=float(delta.max()),
                )
            )
        with (
            np.load(original / w["name"] / "joint_checkpoints.npz") as a,
            np.load(replay / w["name"] / "joint_checkpoints.npz") as b,
        ):
            for key in a.files:
                np.testing.assert_allclose(a[key], b[key], atol=1e-8, rtol=1e-9)
    (report / "trajectory_comparison.json").write_text(
        json.dumps(details, indent=2) + "\n"
    )
    result = dict(
        status="passed",
        source_commit="15ae127fa46e6ed786830b6586022b4350002c20",
        saved_outputs_reused=False,
        processed_observations_copied=True,
        raw_archives_redownloaded=False,
        checkpoints_retrained=True,
        selection_recomputed=True,
        controller_runs=len(details),
        controller_intervals=sum(r["rows"] for r in details),
        max_trajectory_absolute_difference=max(
            r["max_absolute_difference"] for r in details
        ),
        tolerance_atol=2e-5,
        excluded_comparison_fields=["solve_seconds", "mip_gap"],
        scope="Isolated venv and source snapshot; same cached historical observations, not independent reacquisition or independent scientific replication",
    )
    (report / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    subprocess.run(
        ["uv", "pip", "freeze", "--python", args.python],
        stdout=(report / "installed_packages.txt").open("w"),
        check=False,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
