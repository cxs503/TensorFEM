"""Run CUDA parity and report measured speedups. Redirect stdout to a JSON file."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

import torch


ROOT = Path(__file__).resolve().parents[1]


def _run(args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True
    )
    if result.returncode:
        print(result.stdout, file=sys.stderr)
        result.check_returncode()
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--sparse-ny", type=int, default=16)
    parser.add_argument("--require-speedup", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.version.cuda is None:
        parser.error("NVIDIA CUDA is required. No CPU-only result will be emitted.")
    if args.repeat < 1 or args.sparse_ny < 1:
        parser.error("positive repeat count and grid size required")
    tests = sorted(ROOT.glob("tests/test_flow_*.py"))
    sources = sorted(ROOT.glob("src/tensorfem/flow/*.py")) + [
        ROOT / "src/tensorfem/modal.py",
        ROOT / "benchmarks/flow_acceleration.py",
        Path(__file__).resolve(),
    ]
    hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources + tests
    }
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "checks.xml"
        _run(["-m", "pytest", "-q", *map(str, tests), "-k", "cuda", "--junitxml", str(output)])
        cases = ElementTree.parse(output).findall(".//testcase")
        if len(cases) < 6 or any(c.find("skipped") is not None for c in cases):
            raise RuntimeError("incomplete CUDA parity coverage")
        names = [c.attrib["name"] for c in cases]

    reports = []
    for gpu, cpu, ny in [
        ("torch", "torch", 8),
        ("gmres", "gmres", args.sparse_ny),
        ("gmres", "scipy", args.sparse_ny),
    ]:
        report = json.loads(
            _run(
                [
                    "benchmarks/flow_acceleration.py",
                    "--device",
                    "cuda",
                    "--backend",
                    gpu,
                    "--cpu-backend",
                    cpu,
                    "--ny",
                    str(ny),
                    "--repeat",
                    str(args.repeat),
                ]
            )
        )
        reports.append(report)
    # Define acceleration against the sparse CPU direct reference in advance.
    faster = reports[-1]["speedup_cpu_over_cuda"]["total"] > 1.0
    print(
        json.dumps(
            dict(source_sha256=hashes, parity=names, comparisons=reports, faster_than_scipy=faster),
            indent=2,
            allow_nan=False,
        )
    )
    if args.require_speedup and not faster:
        raise SystemExit("No end-to-end speedup over the sparse CPU direct solver")


if __name__ == "__main__":
    main()
