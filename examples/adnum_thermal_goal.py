"""Paired CPU study for the thermal compliance goal. Run from TensorFEM root."""
import argparse
import hashlib
import json
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import scipy
import torch

from tensorfem import thermal, thermal_goal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = random.Random(1405)
    torch.set_num_threads(1)
    k = 1.
    budget = 1.e-4
    metadata = dict(python=platform.python_version(), torch=torch.__version__,
                    numpy=np.__version__, scipy=scipy.__version__, cpu=platform.machine(),
                    k=k, budget=budget, threads=torch.get_num_threads(), repeats=5, seed=1405,
                    source_sha256={m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                                   for m in (thermal, thermal_goal)})
    with args.output.open("x") as stream:
        print(json.dumps(metadata), file=stream)
        for domain in ("square", "L"):
            for n in (4, 8, 16, 24, 32, 48, 64):
                if domain == "square" and n > 24:
                    break
                methods = ["sparse", "implicit_ad"]
                if n <= 24:
                    methods += ["analytic", "ad", "fd"]
                for repeat in range(-1, 5):
                    rng.shuffle(methods)
                    for method in methods:
                        start = time.perf_counter_ns()
                        row = thermal_goal.thermal_goal(n, domain=domain, conductivity=k,
                                                       backend=method, budget=budget)
                        ms = (time.perf_counter_ns() - start) / 1e6
                        record = dict(domain=domain, n=n, backend=method, repeat=repeat,
                                      total_ms=ms, **asdict(row))
                        print(json.dumps(record, allow_nan=False), file=stream, flush=True)
                        if abs(row.derivative+row.value/k) > 1.e-9:
                            raise ArithmeticError("discrete derivative mismatch")
                print(domain, n, row.radius, row.meets_budget, flush=True)


if __name__ == "__main__":
    main()
