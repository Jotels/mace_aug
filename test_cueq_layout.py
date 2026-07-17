"""
Layout-bridge test: the MACE backbone may run with cuequivariance enabled, but the
PAW head is pure e3nn and expects mul_ir layout. MACEBackbone transposes node_feats
back to mul_ir when cueq uses ir_mul (and mul_ir needs no bridge). This test proves,
on CPU, that node_feats coming out of the backbone are valid mul_ir e3nn features
under both cueq layouts — i.e. they rotate under node_feats_irreps' Wigner-D.

cuequivariance's torch ops run on CPU via naive/fallback kernels, so no GPU needed.
The test skips if cuequivariance is not installed.

Run:
    .venv/bin/python test_cueq_layout.py       # standalone
    .venv/bin/python -m pytest test_cueq_layout.py
"""
import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
from e3nn import o3

from train_paw_mace import MACEBackbone, PAWAugModel
from mace.mace.data import AtomicData, Configuration
from mace.mace.tools.utils import AtomicNumberTable
from mace.mace.modules.wrapper_ops import CuEquivarianceConfig, CUET_AVAILABLE
from types import SimpleNamespace

try:
    import pytest

    pytestmark = pytest.mark.skipif(
        not CUET_AVAILABLE, reason="cuequivariance not installed"
    )
except ImportError:
    pytest = None

Z = [1, 8]  # H, O -> schemas 15, 33
HIDDEN = "8x0e + 8x1o + 8x2e"
NUM_INTERACTIONS = 2
R_MAX = 5.0


def _make_batch(positions: np.ndarray, z_table: AtomicNumberTable):
    config = Configuration(
        atomic_numbers=np.array(Z, dtype=np.int64),
        positions=positions.astype(np.float64),
        properties={"energy": np.array(0.0), "forces": np.zeros((len(Z), 3))},
        property_weights={"energy": 0.0, "forces": 0.0},
        cell=np.eye(3) * 20.0,
        pbc=(False, False, False),
        weight=1.0,
        config_type="Default",
        head="Default",
    )
    b = AtomicData.from_config(config, z_table=z_table, cutoff=R_MAX, heads=["Default"])
    b["batch"] = torch.zeros(len(Z), dtype=torch.long)
    b["ptr"] = torch.tensor([0, len(Z)], dtype=torch.long)
    b["head"] = torch.zeros(1, dtype=torch.long)
    b["node_heads"] = torch.zeros(len(Z), dtype=torch.long)
    b["atomic_numbers"] = torch.tensor(Z, dtype=torch.long)
    return b


def _backbone_node_feats_equivariance(layout: str) -> float:
    """Max error between node_feats(rotated positions) and D @ node_feats(positions)."""
    torch.manual_seed(0)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        z_table = AtomicNumberTable(sorted(Z))
        cueq_config = CuEquivarianceConfig(
            enabled=True, layout=layout, group="O3_e3nn", optimize_all=True,
            conv_fusion=False,
        )
        backbone = MACEBackbone(
            atomic_numbers=Z, hidden_irreps=HIDDEN, r_max=R_MAX, max_ell=3,
            num_interactions=NUM_INTERACTIONS, correlation=3, avg_num_neighbors=2.0,
            cueq_config=cueq_config,
        ).double()
        backbone.eval()

        irreps = backbone.node_feats_irreps
        pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]])
        R = o3.rand_matrix().double()

        with torch.no_grad():
            f0 = backbone(_make_batch(pos, z_table))["node_feats"]
            f_rot = backbone(_make_batch(pos @ R.numpy().T, z_table))["node_feats"]
        D = irreps.D_from_matrix(R).double()
        f0_rot = torch.einsum("ij,nj->ni", D, f0)
        return (f_rot - f0_rot).abs().max().item()
    finally:
        torch.set_default_dtype(prev_dtype)


def test_ir_mul_bridge_gives_mul_ir_node_feats():
    err = _backbone_node_feats_equivariance("ir_mul")
    print(f"[cueq ir_mul -> bridged mul_ir] node_feats equivariance error: {err:.2e}")
    assert err < 1e-6, f"bridged node_feats are not valid mul_ir features: {err}"


def test_mul_ir_node_feats_need_no_bridge():
    err = _backbone_node_feats_equivariance("mul_ir")
    print(f"[cueq mul_ir native]            node_feats equivariance error: {err:.2e}")
    assert err < 1e-6, f"mul_ir node_feats are not equivariant: {err}"


def test_full_model_runs_end_to_end_with_cueq():
    """PAWAugModel (backbone + layout bridge + e3nn PAW head) runs with cueq on CPU."""
    torch.manual_seed(0)
    z_table = AtomicNumberTable(sorted(Z))
    cfg = SimpleNamespace(model=SimpleNamespace(enable_cueq=True, cueq_layout="ir_mul"))
    from train_paw_mace import build_cueq_config

    model = PAWAugModel(
        hidden_irreps=HIDDEN, atomic_numbers=Z, target_channel="total", r_max=R_MAX,
        max_ell=3, num_interactions=NUM_INTERACTIONS, correlation=3,
        avg_num_neighbors=2.0, use_tensor_product_for_high_L=True,
        cueq_config=build_cueq_config(cfg),
    )
    model.eval()
    batch = _make_batch(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.1]]), z_table)
    with torch.no_grad():
        out = model(batch, output_order="e3nn")
    # H -> schema 15, O -> schema 33; both must be marked valid in the padded output.
    valid = out["paw_schema_mask"].sum(dim=1).tolist()
    print(f"[full model] per-atom valid PAW lengths: {valid}")
    assert valid == [15, 33]


if __name__ == "__main__":
    if not CUET_AVAILABLE:
        print("cuequivariance not installed; skipping.")
    else:
        test_ir_mul_bridge_gives_mul_ir_node_feats()
        test_mul_ir_node_feats_need_no_bridge()
        test_full_model_runs_end_to_end_with_cueq()
        print("\nAll cueq layout-bridge tests passed (CPU).")
