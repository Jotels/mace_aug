# gpaw_data.py
from __future__ import annotations

import os
# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 defaults
# weights_only=True and rejects them. Match the vendored mace/paw convention so
# this module imports standalone. Set before e3nn.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import io
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import lz4.frame
import numpy as np
import torch
from ase.io import read
from e3nn import o3
from torch.utils.data import Dataset

from paw_mace_model import (
    SCHEMA_L_CHANNELS,
    build_sanvito_blocks,
    build_e3nn_slices,
)
from paw_gpaw_setups import GPAWSetupRegistry, load_registry

MAX_SCHEMA_DIM = 390  # padded target width, matches the model head


"""
GPAW on-site density-matrix -> equivariant ML target.

Pipeline per atom (mirrors run_paw_chgcar.build_training_example_from_chgcar_dual,
but starting from GPAW's packed D_asp instead of VASP's pre-coupled coefficients):

  packed D_sp  --unpack_density-->  D_sii (native (l,m) order, off-diagonals halved)
               --registry.perm --> D grouped into SCHEMA_L_CHANNELS order
               --project_D_to_e3nn--> (pair, L, M) coefficients in e3nn order
               --pad--> [390] vector + mask, exactly as the model outputs.

nspin: 1 -> total only; 2 -> total = D[0]+D[1], mag = D[0]-D[1].
"""


# ----------------------------
# Packing (GPAW `unpack_density`: off-diagonals stored doubled -> halve them)
# ----------------------------

def unpack_density(D_p: np.ndarray, ni: int) -> np.ndarray:
    """
    Invert GPAW's `pack_density`: row-major upper-triangle packing with
    off-diagonals stored as (D_ij + D_ji) = 2*D_ij. Returns the physical
    symmetric (ni, ni) matrix (off-diagonals halved, diagonal untouched).
    """
    iu = np.triu_indices(ni)
    U = np.zeros((ni, ni), dtype=np.float64)
    U[iu] = D_p
    diag = np.diag(np.diag(U))
    off = U - diag  # strictly upper
    return diag + (off + off.T) * 0.5


# ----------------------------
# Forward projection  D_ij -> (pair, L, M) coefficients (e3nn order)
# ----------------------------
# Adjoint of paw_moments.reconstruct_D. reconstruct uses W = w3j * alpha; the raw
# w3j contraction c[M] = sum_ab w3j[a,b,M] D[a,b] exactly inverts it on the
# same-parity (stored) subspace, independent of any real-SH normalization. The
# opposite-parity content of off-diagonal blocks (e.g. L=2 in a p-d block, the
# antisymmetric part of an off-diagonal same-l block) is NOT representable in the
# schema and is dropped -- see roundtrip_residual() to quantify it. Tr(D) is
# exact (diagonal blocks are fully stored).

@lru_cache(maxsize=None)
def build_projection(schema: int) -> dict:
    l_channels = SCHEMA_L_CHANNELS[schema]

    offsets: List[int] = []
    pos = 0
    for l in l_channels:
        offsets.append(pos)
        pos += 2 * l + 1
    N_i = pos

    blocks = build_sanvito_blocks(l_channels)
    e3_slices = build_e3nn_slices(blocks)

    placements = []
    for b in blocks:
        i, j = b["pair"]
        l1, l2, L = b["l1"], b["l2"], b["L"]
        w3j = o3.wigner_3j(l1, l2, L).to(torch.float64)  # [2l1+1, 2l2+1, 2L+1]
        placements.append(
            {
                "row": slice(offsets[i], offsets[i] + 2 * l1 + 1),
                "col": slice(offsets[j], offsets[j] + 2 * l2 + 1),
                "w3j": w3j,
                "coeff": e3_slices[(b["pair"], L)],
            }
        )

    return {"N_i": N_i, "placements": placements, "schema": schema}


def project_D_to_e3nn(D: torch.Tensor, schema: int) -> torch.Tensor:
    """
    D: [N_i, N_i] symmetric (grouped l-channel order). Returns [schema] e3nn-order
    coefficients (grouped by L), matching the model head's output layout.
    """
    proj = build_projection(schema)
    assert D.shape[-1] == proj["N_i"], (D.shape, proj["N_i"], schema)
    c = D.new_zeros(schema)
    for p in proj["placements"]:
        block = D[p["row"], p["col"]]                       # [2l1+1, 2l2+1]
        w3j = p["w3j"].to(dtype=D.dtype, device=D.device)
        c[p["coeff"]] = torch.einsum("abm,ab->m", w3j, block)
    return c


# ----------------------------
# Raw GPAW example IO
# ----------------------------

def _load_npz_lz4(path: Path) -> Dict[str, np.ndarray]:
    with open(path, "rb") as f:
        raw = lz4.frame.decompress(f.read())
    z = np.load(io.BytesIO(raw), allow_pickle=True)
    return {k: z[k] for k in z.keys()}


def _ni_from_packed(p: int) -> int:
    ni = int((math.isqrt(8 * p + 1) - 1) // 2)
    assert ni * (ni + 1) // 2 == p, f"packed length {p} is not triangular"
    return ni


def read_gpaw_dir(dirpath: Path | str) -> dict:
    """
    Read one GPAW example directory (D_asp.npz.lz4 + struc.xyz).

    Returns dict with atomic_numbers, positions, cell, pbc (np), nspin, and
    D_asii: list over atoms of [nspin, ni, ni] physical density matrices (native
    GPAW (l, m) order, off-diagonals already halved).
    """
    dirpath = Path(dirpath)
    atoms = read(dirpath / "struc.xyz")
    atomic_numbers = atoms.get_atomic_numbers().astype(np.int64)
    positions = atoms.get_positions().astype(np.float64)
    cell = np.array(atoms.get_cell()).astype(np.float64)
    pbc = np.array(atoms.get_pbc(), dtype=bool)

    D_asp = _load_npz_lz4(dirpath / "D_asp.npz.lz4")
    n_atoms = len(atomic_numbers)

    nspins = {D_asp[str(a)].shape[0] for a in range(n_atoms)}
    assert len(nspins) == 1, f"inconsistent nspin across atoms: {nspins}"
    nspin = nspins.pop()

    D_asii: List[np.ndarray] = []
    for a in range(n_atoms):
        D_sp = D_asp[str(a)]                                # [nspin, packed]
        ni = _ni_from_packed(D_sp.shape[1])
        D_sii = np.stack([unpack_density(D_sp[s], ni) for s in range(nspin)])
        D_asii.append(D_sii)

    return {
        "atomic_numbers": atomic_numbers,
        "positions": positions,
        "cell": cell,
        "pbc": pbc,
        "nspin": nspin,
        "D_asii": D_asii,
        "material_id": dirpath.name,
    }


# ----------------------------
# Target construction
# ----------------------------

def _permute_to_grouped(D_ii: np.ndarray, perm: torch.Tensor) -> torch.Tensor:
    D = torch.from_numpy(np.ascontiguousarray(D_ii)).to(torch.float64)
    p = perm.to(D.device)
    return D.index_select(0, p).index_select(1, p)


def build_gpaw_targets(
    atomic_numbers: np.ndarray,
    D_asii: List[np.ndarray],
    nspin: int,
    registry: GPAWSetupRegistry,
) -> dict:
    """
    Returns padded e3nn-order targets matching the model head:
      total, total_mask : [n_atoms, 390]
      mag, mag_mask     : [n_atoms, 390]  (zeros/False if nspin == 1)
      has_mag           : bool
    """
    registry.require(atomic_numbers)
    n_atoms = len(atomic_numbers)
    has_mag = nspin == 2

    total = torch.zeros((n_atoms, MAX_SCHEMA_DIM), dtype=torch.float64)
    total_mask = torch.zeros((n_atoms, MAX_SCHEMA_DIM), dtype=torch.bool)
    mag = torch.zeros((n_atoms, MAX_SCHEMA_DIM), dtype=torch.float64)
    mag_mask = torch.zeros((n_atoms, MAX_SCHEMA_DIM), dtype=torch.bool)

    for a in range(n_atoms):
        Z = int(atomic_numbers[a])
        schema = registry.schema(Z)
        perm = registry.perm(Z)

        D_spin = [_permute_to_grouped(D_asii[a][s], perm) for s in range(nspin)]
        D_total = D_spin[0] if nspin == 1 else D_spin[0] + D_spin[1]

        c_total = project_D_to_e3nn(D_total, schema)
        total[a, :schema] = c_total
        total_mask[a, :schema] = True

        if has_mag:
            D_mag = D_spin[0] - D_spin[1]
            mag[a, :schema] = project_D_to_e3nn(D_mag, schema)
            mag_mask[a, :schema] = True

    return {
        "total": total,
        "total_mask": total_mask,
        "mag": mag,
        "mag_mask": mag_mask,
        "has_mag": has_mag,
    }


def roundtrip_residual(D_grouped: torch.Tensor, schema: int) -> float:
    """
    Relative Frobenius norm of the content dropped by the same-parity projection:
    ||D - reconstruct(project(D))|| / ||D||. Zero means the schema captures D
    exactly (always true for schema 15). Quantifies opposite-parity off-diagonal
    loss for a real GPAW matrix. Imports reconstruct lazily to avoid a hard dep.
    """
    from paw_moments import build_reconstruction

    c = project_D_to_e3nn(D_grouped, schema)
    rec = build_reconstruction(schema)
    D_hat = D_grouped.new_zeros((rec["N_i"], rec["N_i"]))
    for p in rec["placements"]:
        W = p["W"].to(dtype=D_grouped.dtype, device=D_grouped.device)
        block = torch.einsum("abm,m->ab", W, c[p["coeff"]])
        D_hat[p["row"], p["col"]] += block  # multiple L share a block -> accumulate
        if p["offdiag"]:
            D_hat[p["col"], p["row"]] += block.transpose(0, 1)
    num = torch.linalg.norm(D_grouped - D_hat)
    den = torch.linalg.norm(D_grouped).clamp_min(1e-30)
    return float(num / den)


# ----------------------------
# Dataset (same item contract as PAWCHGCARDataset -> reuse collate_mace_graphs)
# ----------------------------

class GPAWDensityMatrixDataset(Dataset):
    def __init__(
        self,
        dirs: List[Path | str],
        target_channel: str = "total",
        registry: GPAWSetupRegistry | None = None,
        stats=None,
    ):
        self.dirs = [Path(d) for d in dirs]
        self.registry = registry if registry is not None else load_registry()
        self.stats = stats
        if target_channel not in {"total", "mag"}:
            raise ValueError(f"target_channel must be total or mag, got {target_channel}")
        self.target_channel = target_channel

    def __len__(self) -> int:
        return len(self.dirs)

    def __getitem__(self, idx: int) -> dict:
        dirpath = self.dirs[idx]
        ex = read_gpaw_dir(dirpath)
        tgt = build_gpaw_targets(
            ex["atomic_numbers"], ex["D_asii"], ex["nspin"], self.registry
        )

        atomic_numbers = torch.from_numpy(ex["atomic_numbers"]).long()

        if self.target_channel == "total":
            target = tgt["total"].float()
            mask = tgt["total_mask"]
        else:
            if not tgt["has_mag"]:
                raise ValueError(
                    f"{ex['material_id']} is nspin=1; no 'mag' channel available."
                )
            target = tgt["mag"].float()
            mask = tgt["mag_mask"]

        target_phys = target
        if self.stats is not None:
            from paw_stats import standardize

            target = standardize(target, atomic_numbers, self.target_channel, self.stats)

        return {
            "path": str(dirpath),
            "material_id": ex["material_id"],
            "atomic_numbers": atomic_numbers,
            "positions": torch.from_numpy(ex["positions"]).float(),
            "cell": torch.from_numpy(ex["cell"]).float(),
            "pbc": torch.from_numpy(ex["pbc"]).bool(),
            "target": target,
            "target_phys": target_phys,
            "mask": mask,
            "has_mag": torch.tensor(bool(tgt["has_mag"]), dtype=torch.bool),
        }


def find_gpaw_dirs(data_dir: Path | str) -> List[Path]:
    """All example directories (those containing D_asp.npz.lz4) under data_dir."""
    data_dir = Path(data_dir)
    return sorted(p.parent for p in data_dir.rglob("D_asp.npz.lz4"))
