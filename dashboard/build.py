"""Build the static benchmark dashboard from accepted schema-1 run files."""
import argparse
import json
import math
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from statistics import median

ASSETS = Path(__file__).resolve().parent
RUN_NAME = re.compile(r"run-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\.json")


# The public Version history recipe in benchmark/README.md. The suite owns the constructor settings.
HISTORY_CONFIGURATIONS = {
    ("IGF3D", "direct-64"),
    ("IGF3D", "potential-fd-64"),
    ("BarnesHutSC", "depth3-order2"),
    ("GaussianSC", "fit"),
    ("DirectSC", "pairwise"),
}


def check_perlmutter(run):
    machine = run["machine"]
    backends = {m["backend"] for m in run["measurements"]}
    if machine["os"] != "Linux" or "EPYC 7763" not in machine["cpu"]:
        raise ValueError("official history requires a Perlmutter EPYC 7763 node")
    if machine["threads"] != 1 or machine["fft_threads"] != 1:
        raise ValueError("official history requires one Julia thread and one FFTW thread")
    if not re.fullmatch(r"[0-9]+", machine.get("cpu_allowed_list", "")):
        raise ValueError("official history requires one pinned Linux CPU ID")
    if backends == {"CPU"} and "gpu" not in machine:
        return
    if backends == {"CUDA"}:
        gpu = machine["gpu"]
        gib = gpu["memory_bytes"] / 2**30
        if "A100" not in gpu["model"] or not 36 <= gib <= 41 or gpu["visible_devices"] != 1:
            raise ValueError("official CUDA history requires one visible A100 40 GB")
        return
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
    if "label" in run:
        if not isinstance(run["label"], str):
            raise ValueError("label must be a string")
        summary["label"] = run["label"]
    if perlmutter:
        check_perlmutter(run)
        summary["reference_system"] = "NERSC Perlmutter"
    summary["raw"] = f"runs/{path.name}"
    summary["measurements"] = []
    if not run["measurements"]:
        raise ValueError("empty measurements")
    for m in run["measurements"]:
        if m["measurement"] != "end_to_end":
            if perlmutter:
                raise ValueError("submit only end_to_end measurements to official history")
            continue
        if perlmutter:
            selection = (m["solver"], m["configuration"]["name"])
            if (selection not in HISTORY_CONFIGURATIONS or m["precision"] not in ("Float32", "Float64")
                    or len(m["samples_ms"]) != 5):
                raise ValueError("expected a canonical Float32 or Float64 version-history measurement with five samples")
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


def order_runs(runs, records, git_order):
    # First-parent merges establish acceptance order. Runs in one submission share a rank.
    rank = {}
    if git_order and runs:
        log = subprocess.run(
            ["git", "-C", str(records.resolve()), "log", "--first-parent", "--reverse",
             "--diff-merges=first-parent", "--no-renames", "--diff-filter=A", "--format=commit:%H",
             "--name-only", "--relative", "--", "."], check=True, text=True, capture_output=True)
        submission = 0
        for line in log.stdout.splitlines():
            if line.startswith("commit:"):
                submission += 1
            elif line:
                rank.setdefault(line, submission)

    def key(run):
        name = Path(run["raw"]).name
        if git_order and name not in rank:
            raise ValueError(f"missing Git addition for {name}; use a complete history checkout")
        measured = datetime.fromisoformat(run["measured_at_utc"].replace("Z", "+00:00"))
        return rank.get(name, 0), measured, name

    runs.sort(key=key)


def build(records, output, perlmutter, git_order=False):
    if not records.is_dir():
        raise ValueError(f"missing run directory: {records}")
    # A fresh output directory keeps stale raw records out of the Pages artifact.
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"use an empty output directory: {output}")
    paths = sorted(records.iterdir())
    runs = []
    cases = {}
    for path in paths:
        if path.is_symlink() or not path.is_file() or not RUN_NAME.fullmatch(path.name):
            raise ValueError(f"expected a runner-produced run-UUID.json: {path}")
        try:
            run = load_run(path, perlmutter)
            if perlmutter:
                for measurement in run["measurements"]:
                    key = run["suite_commit"], measurement["solver"]
                    case = measurement["case"]
                    if cases.setdefault(key, case) != case:
                        raise ValueError(f"{key[1]} must use one physical case across devices and precisions in a suite")
            runs.append(run)
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{path}: {error}") from error
    order_runs(runs, records, git_order)
    (output / "runs").mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copyfile(path, output / "runs" / path.name)
    html = (ASSETS / "index.html").read_text(encoding="utf-8")
    if not perlmutter:
        html = html.replace('id="preview-label" hidden', 'id="preview-label"')
    (output / "index.html").write_text(html, encoding="utf-8")
    for name in ("style.css", "dashboard.js"):
        shutil.copyfile(ASSETS / name, output / name)
    (output / "data.json").write_text(json.dumps(runs, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(f"Built {len(runs)} runs, {sum(len(r['measurements']) for r in runs)} measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--perlmutter", action="store_true", help="check official reference profiles")
    parser.add_argument("--git-order", action="store_true", help="order accepted submissions by first-parent Git history")
    args = parser.parse_args()
    build(args.records, args.output, args.perlmutter, args.git_order)
