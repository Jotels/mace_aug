# test_paw_moments.py
"""
Unit tests for paw_moments: reconstruction correctness in isolation.

Run: python test_paw_moments.py
"""
from __future__ import annotations

import os
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from pathlib import Path

import numpy as np
import torch
from e3nn import o3

from run_paw_chgcar import build_training_example_from_chgcar_dual
from paw_mace_model import (
    SCHEMA_L_CHANNELS,
    build_sanvito_blocks,
    build_e3nn_slices,
)
from paw_moments import (
    build_reconstruction,
    reconstruct_D,
    spectral_moments,
    moments_from_coeffs,
    moment_regularization_loss,
    tr_d2_closed_form,
)
from paw_basis_transform import e3nn_coeff_block_to_sanvito

torch.manual_seed(0)
SCHEMAS = [15, 33, 78, 138, 390]

# One representative atomic number per schema (from Z_TO_SCHEMA).
Z_FOR_SCHEMA = {15: 1, 33: 8, 78: 35, 138: 27, 390: 57}


def _project_coeffs_from_D(schema: int, D: torch.Tensor) -> torch.Tensor:
    """Forward map D -> stored e3nn coeffs c (the projection reconstruct_D inverts).

    c[L] = sum_{m1,m2} w3j(l1,l2,L)[m1,m2,:] * D[i-block, j-block]  for each stored block.
    Returns a [schema]-length e3nn-order coefficient vector.
    """
    l_channels = SCHEMA_L_CHANNELS[schema]
    offsets, pos = [], 0
    for l in l_channels:
        offsets.append(pos)
        pos += 2 * l + 1

    blocks = build_sanvito_blocks(l_channels)
    e3_slices = build_e3nn_slices(blocks)
    c = torch.zeros(schema, dtype=torch.float64)

    for b in blocks:
        i, j = b["pair"]
        l1, l2, L = b["l1"], b["l2"], b["L"]
        w3j = o3.wigner_3j(l1, l2, L).to(torch.float64)
        row = slice(offsets[i], offsets[i] + 2 * l1 + 1)
        col = slice(offsets[j], offsets[j] + 2 * l2 + 1)
        block = D[row, col]                      # [2l1+1, 2l2+1]
        c[e3_slices[(b["pair"], L)]] = torch.einsum("abm,ab->m", w3j, block)

    return c


def _random_symmetric_same_parity(schema: int) -> torch.Tensor:
    """A symmetric matrix that lives entirely in the recoverable (same-parity)
    subspace: build it by reconstructing from random coefficients."""
    c = torch.randn(schema, dtype=torch.float64)
    idx, D = reconstruct_D(c.unsqueeze(0), torch.tensor([Z_FOR_SCHEMA[schema]]))[schema]
    return D[0]


def test_a_alpha_roundtrip():
    """reconstruct_D inverts the projection on the same-parity subspace."""
    for schema in SCHEMAS:
        # A matrix already in the recoverable subspace must survive project->reconstruct.
        D = _random_symmetric_same_parity(schema)
        c = _project_coeffs_from_D(schema, D)
        _, D_back = reconstruct_D(c.unsqueeze(0), torch.tensor([Z_FOR_SCHEMA[schema]]))[schema]
        err = (D_back[0] - D).abs().max().item()
        assert err < 1e-6, f"schema {schema}: reconstruct(project(D)) err={err:.2e}"
        # Reconstruction must be symmetric.
        sym_err = (D_back[0] - D_back[0].T).abs().max().item()
        assert sym_err < 1e-10, f"schema {schema}: D not symmetric, err={sym_err:.2e}"
    print("[PASS] (a) alpha round-trip + symmetry")


def test_b_moments_equal_eigh():
    """spectral_moments == sum of eigenvalue powers (eigh only in the test)."""
    orders = [1, 2, 3, 4]
    for schema in SCHEMAS:
        c = torch.randn(4, schema, dtype=torch.float64)
        an = torch.tensor([Z_FOR_SCHEMA[schema]] * 4)
        pad = torch.zeros(4, 390, dtype=torch.float64)
        pad[:, :schema] = c
        m, valid = moments_from_coeffs(pad, an, orders)
        assert valid.all()

        _, D = reconstruct_D(pad, an)[schema]
        for row in range(4):
            evals = np.linalg.eigvalsh(D[row].numpy())
            for k_i, k in enumerate(orders):
                ref = float((evals ** k).sum())
                got = float(m[row, k_i])
                assert abs(got - ref) < 1e-7 * max(1.0, abs(ref)), (
                    f"schema {schema} row {row} k={k}: moments={got} eigh={ref}"
                )
    print("[PASS] (b) moments == sum lambda^k")


def test_c_convention_independence():
    """Tr(D^k) invariant to e3nn vs Sanvito coefficient ordering/basis."""
    orders = [1, 2, 3]
    for schema in SCHEMAS:
        an = torch.tensor([Z_FOR_SCHEMA[schema]])
        pad_e3 = torch.zeros(1, 390, dtype=torch.float64)
        pad_e3[:, :schema] = torch.randn(1, schema, dtype=torch.float64)

        # e3nn-order moments (production path).
        m_e3, _ = moments_from_coeffs(pad_e3, an, orders)

        # Convert e3nn coeffs -> Sanvito basis per block, reconstruct a Sanvito-order
        # matrix, and confirm the moments match (Q_L is orthogonal within an L-irrep).
        l_channels = SCHEMA_L_CHANNELS[schema]
        blocks = build_sanvito_blocks(l_channels)
        e3_slices = build_e3nn_slices(blocks)
        offsets, pos = [], 0
        for l in l_channels:
            offsets.append(pos)
            pos += 2 * l + 1

        rec = build_reconstruction(schema)
        N = rec["N_i"]
        D_san = torch.zeros(N, N, dtype=torch.float64)
        for b in blocks:
            i, j = b["pair"]
            l1, l2, L = b["l1"], b["l2"], b["L"]
            c_e3 = pad_e3[0, e3_slices[(b["pair"], L)]]
            c_san = e3nn_coeff_block_to_sanvito(c_e3, L)          # orthogonal rotation
            # Reconstruct block from the Sanvito coeffs (rotated within the L-irrep).
            w3j = o3.wigner_3j(l1, l2, L).to(torch.float64)
            denom = (w3j ** 2).sum(dim=(0, 1))
            alpha = torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))
            block = torch.einsum("abm,m->ab", w3j * alpha.view(1, 1, -1), c_san)
            row = slice(offsets[i], offsets[i] + 2 * l1 + 1)
            col = slice(offsets[j], offsets[j] + 2 * l2 + 1)
            D_san[row, col] = D_san[row, col] + block
            if i != j:
                D_san[col, row] = D_san[col, row] + block.T

        m_san = spectral_moments(D_san.unsqueeze(0), orders)[0]
        # Relative tolerance: Tr(D^k) grows like coeff^k, so compare against scale.
        scale = m_e3[0].abs().clamp_min(1.0)
        err = ((m_e3[0] - m_san).abs() / scale).max().item()
        assert err < 1e-6, f"schema {schema}: convention-dependent moments rel-err={err:.2e}"
    print("[PASS] (c) convention independence (e3nn vs Sanvito)")


def test_e_tr_d2_closed_form():
    """tr_d2_closed_form == spectral_moments(D, [2])."""
    for schema in SCHEMAS:
        an = torch.tensor([Z_FOR_SCHEMA[schema]] * 3)
        pad = torch.zeros(3, 390, dtype=torch.float64)
        pad[:, :schema] = torch.randn(3, schema, dtype=torch.float64)

        m, _ = moments_from_coeffs(pad, an, [2])
        closed = tr_d2_closed_form(pad, an)
        scale = m[:, 0].abs().clamp_min(1.0)
        err = ((m[:, 0] - closed).abs() / scale).max().item()
        assert err < 1e-6, f"schema {schema}: Tr(D^2) closed-form rel-err={err:.2e}"
    print("[PASS] (e) Tr(D^2) closed form == dense trace")


def test_grad_flows_and_is_finite():
    """Gradients flow to coefficients and stay finite even on degenerate spectra."""
    schema = 138
    an = torch.tensor([Z_FOR_SCHEMA[schema]])
    # All-equal coefficients -> highly degenerate D; eigh would blow up, moments don't.
    pad = torch.zeros(1, 390, dtype=torch.float64, requires_grad=True)
    m, _ = moments_from_coeffs(pad, an, [1, 2, 3])
    loss = m.sum()
    loss.backward()
    assert torch.isfinite(pad.grad).all(), "non-finite grad through moments"
    print("[PASS] (grad) finite gradients through degenerate spectrum")


def test_moment_regularization_loss():
    """Moment regularizer is zero on exact matches, positive on perturbations, and differentiable."""
    schema = 138
    an = torch.tensor([Z_FOR_SCHEMA[schema]] * 2)
    target = torch.zeros(2, 390, dtype=torch.float64)
    target[:, :schema] = torch.randn(2, schema, dtype=torch.float64)

    loss, stats = moment_regularization_loss(target, target, an)
    assert abs(float(loss)) < 1e-14
    assert abs(float(stats["moment_tr1_rel_mse"])) < 1e-14
    assert abs(float(stats["moment_tr2_rel_mse"])) < 1e-14

    pred = target.clone().detach()
    pred[:, 0] = pred[:, 0] + 0.1
    pred.requires_grad_(True)
    loss, stats = moment_regularization_loss(pred, target, an)
    assert float(loss.detach()) > 0.0
    assert float(stats["moment_tr1_rel_mse"].detach()) > 0.0
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0.0

    disabled, _ = moment_regularization_loss(
        pred,
        target,
        an,
        lambda_tr1=0.0,
        lambda_tr2=0.0,
    )
    assert abs(float(disabled.detach())) < 1e-14
    print("[PASS] (loss) moment regularization zero/positive/grad checks")


def test_local_chgcar_moment_diagnostic():
    """Smoke-test moment reconstruction on one local CHGCAR when ./data is available."""
    files = sorted(Path("data").glob("*.chgcar.lz4"))
    if not files:
        print("[SKIP] (chgcar) no local data/*.chgcar.lz4 files")
        return

    batch, targets = build_training_example_from_chgcar_dual(
        str(files[0]),
        target_order="e3nn",
    )
    target = targets["total_target"].double()
    atomic_numbers = batch.atomic_numbers.long()

    moments, valid = moments_from_coeffs(target, atomic_numbers, [1, 2])
    assert valid.all()
    assert torch.isfinite(moments).all()

    loss, _ = moment_regularization_loss(target, target, atomic_numbers)
    assert abs(float(loss)) < 1e-14
    print(
        "[PASS] (chgcar) "
        f"{files[0]} atoms={atomic_numbers.numel()} "
        f"TrD_mean={moments[:, 0].mean().item():.6g} "
        f"TrD2_mean={moments[:, 1].mean().item():.6g}"
    )


if __name__ == "__main__":
    test_a_alpha_roundtrip()
    test_b_moments_equal_eigh()
    test_c_convention_independence()
    test_e_tr_d2_closed_form()
    test_grad_flows_and_is_finite()
    test_moment_regularization_loss()
    test_local_chgcar_moment_diagnostic()
    print("\nAll paw_moments tests passed.")
