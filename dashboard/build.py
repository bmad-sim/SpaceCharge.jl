"""Build the static benchmark dashboard from accepted schema-1 run files."""
import argparse
import json
import math
import re
import shutil
from pathlib import Path
from statistics import median

ASSETS = Path(__file__).resolve().parent
RUN_NAME = re.compile(r"run-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\.json")


def check_perlmutter(run):
    machine = run["machine"]
    backends = {m["backend"] for m in run["measurements"]}
    if machine["os"] != "Linux" or "EPYC 7763" not in machine["cpu"]:
        raise ValueError("official history requires a Perlmutter EPYC 7763 node")
    if backends == {"CPU"} and "gpu" not in machine:
        if machine["threads"] not in (1, 2, 4, 8, 16, 32, 64) or machine["fft_threads"] != machine["threads"]:
            raise ValueError("Perlmutter CPU profiles require equal Julia and FFTW counts in 1/2/4/8/16/32/64")
    elif backends == {"CUDA"}:
        gpu = machine["gpu"]
        gib = gpu["memory_bytes"] / 2**30
        if "A100" not in gpu["model"] or not 36 <= gib <= 41 or gpu["visible_devices"] != 1:
            raise ValueError("official CUDA history requires one visible A100 40 GB")
    else:
        raise ValueError("submit CPU-node and GPU-node reference runs separately")


def load_run(path, perlmutter):
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["schema"] != 1:
        raise ValueError("expected schema 1")
    if run["source_dirty"] is not False or run["suite_dirty"] is not False:
        raise ValueError("history requires clean source and suite checkouts")
    for key in ("source_commit", "suite_commit"):
        if not re.fullmatch(r"[0-9a-f]{40}", run[key]):
            raise ValueError(f"invalid {key}")

    summary = {key: run[key] for key in
               ("source_commit", "suite_commit", "measured_at_utc", "machine", "software")}
    if perlmutter:
        check_perlmutter(run)
        summary["reference_system"] = "NERSC Perlmutter"
    summary["raw"] = f"runs/{path.name}"
    summary["measurements"] = []
    if not run["measurements"]:
        raise ValueError("empty measurements")
    for m in run["measurements"]:
        samples = m["samples_ms"]
        if not samples or not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in samples):
            raise ValueError("expected positive, finite samples_ms")
        for field in (m["case"]["name"], m["configuration"]["name"], m["solver"],
                      m["backend"], m["precision"], m["measurement"], run["machine"]["name"]):
            if not isinstance(field, str) or not field:
                raise ValueError("missing measurement or machine label")
        if not isinstance(m["case"]["npart"], int) or m["case"]["npart"] < 1:
            raise ValueError("invalid particle count")
        item = {key: m[key] for key in
                ("case", "solver", "configuration", "backend", "precision", "measurement")}
        summary["measurements"].append(dict(item, median_ms=median(samples), samples=len(samples)))
    return summary


def build(records, output, perlmutter):
    if not records.is_dir():
        raise ValueError(f"missing run directory: {records}")
    # A fresh output directory keeps stale raw records out of the Pages artifact.
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"use an empty output directory: {output}")
    paths = sorted(records.iterdir())
    runs = []
    for path in paths:
        if path.is_symlink() or not path.is_file() or not RUN_NAME.fullmatch(path.name):
            raise ValueError(f"expected a runner-produced run-UUID.json: {path}")
        try:
            runs.append(load_run(path, perlmutter))
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
    (output / "runs").mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copyfile(path, output / "runs" / path.name)
    for name in ("index.html", "style.css", "dashboard.js"):
        shutil.copyfile(ASSETS / name, output / name)
    (output / "data.json").write_text(json.dumps(runs, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(f"Built {len(runs)} runs, {sum(len(r['measurements']) for r in runs)} measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--perlmutter", action="store_true", help="check official reference profiles")
    args = parser.parse_args()
    build(args.records, args.output, args.perlmutter)
