"""Numerical verification for independent FP64 PCG columns."""

import pytest
import torch

from tensorfem.batched_pcg import batched_pcg
from tensorfem.sparse_core import assemble_coo, conjugate_gradient

D = torch.float64


@pytest.mark.parametrize("n", [6, 30])
@pytest.mark.parametrize("check_every", [1, 8])
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_two_phase_springs_match_direct_and_scalar_cg(n, check_every, device):
    # Spring chain with positive ground springs. Phase matrices are
    # assembled once, then reused across different material/load columns.
    ground = torch.eye(n, dtype=D, device=device) * 0.1
    edge = torch.arange(n - 1, device=device)
    dofs = torch.stack([edge, edge + 1], dim=1)
    k = ground.new_tensor([[1.0, -1.0], [-1.0, 1.0]])
    k1 = assemble_coo(k.expand(n - 1, -1, -1), dofs, n)
    k2 = ground.to_sparse()
    factors = ground.new_tensor([1.0, 3.0, 0.25, 17.0, 2.0])

    def apply(x):
        return torch.sparse.mm(k1, x) * factors + torch.sparse.mm(k2, x)

    a = k1.to_dense()[None] * factors[:, None, None] + ground
    b = torch.arange(n * len(factors), dtype=D, device=device).reshape(n, -1).cos()
    b[:, 0] = 0.0
    ref = torch.linalg.solve(a, b.T.unsqueeze(-1)).squeeze(-1).T
    guess = torch.ones_like(b)
    guess[:, 1] = ref[:, 1]
    result = batched_pcg(
        apply,
        b,
        a.diagonal(dim1=1, dim2=2).T,
        x0=guess,
        rtol=1e-10,
        check_every=check_every,
    )
    assert result.iterations.tolist()[:2] == [0, 0]
    assert torch.equal(result.x[:, 0], torch.zeros_like(b[:, 0]))
    assert result.relative_residual[0] == 0
    rel = (b - apply(result.x)).norm(dim=0)[1:] / b.norm(dim=0)[1:]
    torch.testing.assert_close(result.relative_residual[1:], rel, rtol=1e-5, atol=1e-13)
    assert rel.max() <= 1e-10
    torch.testing.assert_close(result.x, ref, atol=1e-8, rtol=1e-8)
    scalar = conjugate_gradient(a[2], b[:, 2], diagonal=a[2].diagonal(), rtol=1e-10)
    assert scalar.converged
    torch.testing.assert_close(result.x[:, 2], scalar.x, atol=1e-8, rtol=1e-8)


def test_masked_convergence_and_last_partial_interval():
    diag = torch.tensor([[1.0], [2.0], [4.0]], dtype=D)
    b = torch.tensor([[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=D)
    result = batched_pcg(
        lambda x: diag * x, b, torch.ones_like(diag), check_every=8, maxiter=3
    )
    assert result.iterations.tolist() == [1, 2, 3]
    torch.testing.assert_close(result.x, b / diag)


def test_invalid_inputs_and_breakdowns_fail_closed():
    b = torch.ones(4, 3, dtype=D)
    with pytest.raises(ValueError):
        batched_pcg(torch.neg, b.float(), b)
    with pytest.raises(ValueError):
        batched_pcg(torch.neg, b, -b)
    with pytest.raises(ValueError):
        batched_pcg(torch.neg, b, b, x0=b * float("nan"))
    with pytest.raises(ValueError):
        batched_pcg(torch.neg, b * 1e-200, b)
    with pytest.raises(ValueError):
        batched_pcg(torch.neg, b, b, check_every=0)
    with pytest.raises(ValueError):
        batched_pcg(torch.sum, b, b)
    with pytest.raises(RuntimeError, match="breakdown"):
        batched_pcg(lambda v: v * b.new_tensor([1.0, -1.0, 1.0]), b, b)
    with pytest.raises(RuntimeError, match="breakdown"):
        batched_pcg(lambda v: v * float("nan"), b, b)
    with pytest.raises(RuntimeError, match="tolerance"):
        batched_pcg(
            lambda v: v * b.new_tensor([[1.0], [2.0], [3.0], [4.0]]), b, b, maxiter=1
        )
