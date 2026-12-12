"""ADNUM R2: benchmark existing beam and reusable element-local AD response."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.integrate import simpson, solve_bvp
from torch.func import jacrev, vmap

from tensorfem.beam_large_deflection import _element_scalar_energy, solve_corotational_beam
from tensorfem.element_energy_ad import element_energy_response


def oracle():
    x = np.linspace(0., 1., 101)
    result = solve_bvp(lambda x, y: np.vstack((y[1], -np.cos(y[0]))),
                       lambda a, b: np.array([a[0], b[1]]),
                       x, np.zeros((2, x.size)), tol=1e-10)
    if not result.success:
        raise RuntimeError(result.message)
    x = np.linspace(0., 1., 2001)
    theta = result.sol(x)[0]
    return float(simpson(np.sin(theta), x=x))


def timed(work, repeats):
    for _ in range(3):
        work()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        output = work()
        samples.append(time.perf_counter() - start)
    return output, samples


def main():
    torch.set_num_threads(1)
    kernel_rows = []
    for n in (16, 128, 1024):
        nodes = torch.tensor([0., 0., 1., 0.], dtype=torch.float64).repeat(n, 1)
        q = .1 * torch.randn(n, 6, dtype=torch.float64,
                             generator=torch.Generator().manual_seed(12))
        lengths = torch.ones(n, dtype=q.dtype)

        def elem(q, nodes, length):
            return _element_scalar_energy(q, nodes, 1e4, 1., length)

        def legacy():
            return (vmap(jacrev(elem))(q, nodes, lengths),
                    vmap(jacrev(jacrev(elem)))(q, nodes, lengths))

        f0, k0 = legacy()
        for mode, chunk in (("legacy", None), ("reverse", None), ("forward", None),
                            ("reverse", 64)):
            def work():
                if mode == "legacy":
                    return legacy()
                _, f, k = element_energy_response(elem, q, nodes, lengths, mode=mode,
                                                  chunk_size=chunk)
                return f, k

            (f, k), samples = timed(work, 7)
            ef = float(torch.linalg.vector_norm(f-f0)/torch.linalg.vector_norm(f0))
            ek = float(torch.linalg.vector_norm(k-k0)/torch.linalg.vector_norm(k0))
            assert max(ef, ek) < 1e-12
            kernel_rows.append(dict(n=n, mode=mode, chunk=chunk, seconds=samples,
                                    force_rel_error=ef, tangent_rel_error=ek))
    solve_rows = []
    reference = oracle()
    for n in (4, 8, 16):
        kwargs = dict(n_elements=n, ea=1e4, ei=1., tip_force=1., load_steps=6)
        legacy = solve_corotational_beam(**kwargs)
        for mode in ("legacy", "reverse", "forward"):
            def work():
                return solve_corotational_beam(**kwargs, derivative_backend=mode)

            solution, samples = timed(work, 5)
            delta = float(np.max(np.abs(solution.displacement-legacy.displacement)))
            error = abs(solution.tip_y-reference)/abs(reference)
            assert solution.converged and legacy.converged and delta < 1e-9 and error < .02
            solve_rows.append(dict(n=n, mode=mode, seconds=samples,
                                   converged=solution.converged, iterations=solution.iterations,
                                   tip_y=solution.tip_y, residual=solution.residual_norm,
                                   displacement_max_difference=delta, relative_oracle_error=error))
    output = dict(scope="FP64 CPU; local replay of patched beam solver excerpt, not full repository CI",
                  base="45f29e446b3a2e1f9a8873621fceb2a725c0d4aa",
                  beam_blob="b5b066a187159ec8f5ab933477b4202f627bc9c8",
                  python=platform.python_version(), torch=torch.__version__,
                  numpy=np.__version__, scipy=scipy.__version__, machine=platform.machine(),
                  threads=torch.get_num_threads(), oracle_tip_y=reference,
                  kernel=kernel_rows, solve=solve_rows)
    Path("adnum_r2_evidence.json").write_text(json.dumps(output, indent=2)+"\n")
    for label, rows in (("kernel", kernel_rows), ("solve", solve_rows)):
        for r in rows:
            print(label, r['n'], r['mode'], r.get('chunk'),
                  round(1e3*np.median(r['seconds']), 3), r.get('relative_oracle_error'),
                  r.get('iterations'))


if __name__ == "__main__":
    main()
