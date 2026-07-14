# run_paw_chgcar.py
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from pymatgen.io.vasp.outputs import Chgcar
from pymatgen.core.periodic_table import Element
from paw_basis_transform import (
    sanvito_to_e3nn_with_basis_padded,
    e3nn_to_sanvito_with_basis_padded,
)
from paw_mace_model import (
    Z_TO_SCHEMA,
    PERMS,
    SCHEMA_IRREPS,
    expected_dim,
)
import tempfile
import lz4.frame
from contextlib import contextmanager

# ----------------------------
# CHGCAR augmentation parsing
# ----------------------------
def read_text_maybe_lz4(path: str) -> list[str]:
    path = str(path)

    if path.endswith(".lz4"):
        with lz4.frame.open(path, mode="rt", errors="replace") as f:
            return f.readlines()

    with open(path, "r", errors="replace") as f:
        return f.readlines()


@contextmanager
def materialized_chgcar_path(path: str):
    """
    pymatgen Chgcar.from_file does not reliably read .lz4 directly.
    If input is .lz4, decompress to a temporary file and yield that path.
    """
    path = str(path)

    if not path.endswith(".lz4"):
        yield path
        return

    with tempfile.NamedTemporaryFile(suffix=".chgcar", delete=True) as tmp:
        with lz4.frame.open(path, mode="rb") as src:
            tmp.write(src.read())
            tmp.flush()
            yield tmp.name
def parse_aug_channels_from_file(
    chgcar_path: str,
    atomic_numbers: np.ndarray,
    lines: list[str] | None = None,
) -> Dict[str, List[np.ndarray] | None]:
    """
    Parse VASP CHGCAR augmentation occupancy blocks directly from raw text.

    Returns:
      {
        "total": list[np.ndarray], always present if CHGCAR is usable,
        "mag":   list[np.ndarray] or None
      }

    For collinear ISPIN=2 CHGCAR:
      first n_atoms augmentation blocks  -> total charge augmentation
      second n_atoms augmentation blocks -> magnetization augmentation

    For nonmagnetic CHGCAR:
      only n_atoms augmentation blocks -> total

    `lines` lets a caller that has already read the file text pass it in, to avoid
    a second decompress/read (see build_stats_example_from_chgcar).
    """
    if lines is None:
        lines = read_text_maybe_lz4(chgcar_path)

    aug_blocks = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("augmentation occupancies"):
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed augmentation header: {line}")

            ion_index = int(parts[2]) - 1
            n_values = int(parts[3])

            vals = []
            i += 1

            while i < len(lines) and len(vals) < n_values:
                vals.extend(float(x) for x in lines[i].split())
                i += 1

            vals = np.asarray(vals[:n_values], dtype=float)

            if vals.shape[0] != n_values:
                raise ValueError(
                    f"Expected {n_values} augmentation values for ion {ion_index + 1}, "
                    f"got {vals.shape[0]}"
                )

            aug_blocks.append((ion_index, vals))
            continue

        i += 1

    n_atoms = len(atomic_numbers)

    if len(aug_blocks) == n_atoms:
        total_blocks = aug_blocks
        mag_blocks = None

    elif len(aug_blocks) == 2 * n_atoms:
        total_blocks = aug_blocks[:n_atoms]
        mag_blocks = aug_blocks[n_atoms:2 * n_atoms]

    elif len(aug_blocks) == 4 * n_atoms:
        # Noncollinear: total + mx + my + mz.
        # For now, expose only total and vector magnetization components separately.
        total_blocks = aug_blocks[:n_atoms]
        mag_blocks = None
        # You can extend this later to mx/my/mz if needed.
        raise NotImplementedError(
            "Found 4*n_atoms augmentation blocks, likely noncollinear CHGCAR. "
            "Extend parser to return mag_x/mag_y/mag_z."
        )

    else:
        raise ValueError(
            f"Found {len(aug_blocks)} augmentation blocks in raw CHGCAR text, "
            f"but structure has {n_atoms} atoms. Expected n_atoms, 2*n_atoms, or 4*n_atoms."
        )

    def sort_and_validate(blocks, label: str) -> List[np.ndarray]:
        sorted_vecs = [None] * n_atoms

        for ion_index, vals in blocks:
            if ion_index < 0 or ion_index >= n_atoms:
                raise ValueError(f"{label}: invalid augmentation ion index {ion_index + 1}")
            sorted_vecs[ion_index] = vals

        for atom_i, vals in enumerate(sorted_vecs):
            if vals is None:
                raise ValueError(f"{label}: missing augmentation vector for atom {atom_i + 1}")

            z = int(atomic_numbers[atom_i])
            expected = Z_TO_SCHEMA[z]

            if vals.shape[0] != expected:
                raise ValueError(
                    f"{label}: atom {atom_i + 1} Z={z}: CHGCAR has {vals.shape[0]} values, "
                    f"but schema expects {expected}."
                )

        return sorted_vecs

    total = sort_and_validate(total_blocks, "total")
    mag = sort_and_validate(mag_blocks, "mag") if mag_blocks is not None else None

    return {
        "total": total,
        "mag": mag,
    }
def parse_aug_from_file(chgcar_path: str, atomic_numbers: np.ndarray) -> List[np.ndarray]:
    return parse_aug_channels_from_file(chgcar_path, atomic_numbers)["total"]
def pack_aug_padded_sanvito(
    aug_vectors: List[np.ndarray],
    atomic_numbers: np.ndarray,
    max_dim: int = 390,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pads raw Sanvito/CHGCAR-order augmentation vectors to [n_atoms, 390].
    """
    n_atoms = len(atomic_numbers)
    y = torch.zeros((n_atoms, max_dim), dtype=torch.float32)
    mask = torch.zeros((n_atoms, max_dim), dtype=torch.bool)

    for i, vals in enumerate(aug_vectors):
        schema = Z_TO_SCHEMA[int(atomic_numbers[i])]
        assert len(vals) == schema
        y[i, :schema] = torch.tensor(vals, dtype=torch.float32)
        mask[i, :schema] = True

    return y, mask
def pack_optional_aug_padded_sanvito(
    aug_vectors: List[np.ndarray] | None,
    atomic_numbers: np.ndarray,
    max_dim: int = 390,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Pads optional augmentation vectors.

    If aug_vectors is None:
      returns zero target, all-False mask, present=False.
    """
    n_atoms = len(atomic_numbers)

    if aug_vectors is None:
        y = torch.zeros((n_atoms, max_dim), dtype=torch.float32)
        mask = torch.zeros((n_atoms, max_dim), dtype=torch.bool)
        return y, mask, False

    y, mask = pack_aug_padded_sanvito(aug_vectors, atomic_numbers, max_dim=max_dim)
    return y, mask, True



# ----------------------------
# Minimal batch object
# ----------------------------

class SimpleBatch:
    """
    Adapt this to whatever your MACE backbone expects.

    Official MACE usually expects graph/radius/neighborhood data, not just
    positions. In practice, build this with MACE's own data utilities.
    """
    def __init__(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
    ):
        self.atomic_numbers = atomic_numbers
        self.positions = positions
        self.cell = cell
        self.pbc = pbc


def load_structure_from_chgcar(chgcar_path: str):
    """
    Load structure directly from CHGCAR, supporting plain CHGCAR and .lz4 CHGCAR.
    """
    with materialized_chgcar_path(chgcar_path) as readable_path:
        chgcar = Chgcar.from_file(readable_path)

    structure = chgcar.structure

    atomic_numbers = np.asarray([site.specie.Z for site in structure], dtype=int)
    positions = np.asarray(structure.cart_coords, dtype=float)
    cell = np.asarray(structure.lattice.matrix, dtype=float)
    pbc = np.asarray([True, True, True], dtype=bool)

    return structure, atomic_numbers, positions, cell, pbc


# ----------------------------
# Formatting predicted augmentation blocks
# ----------------------------

def format_aug_block(atom_index_1based: int, values: np.ndarray, values_per_line: int = 5) -> str:
    """
    Returns a VASP-like augmentation occupancy block as text.
    This does not rewrite the whole CHGCAR safely by itself; use it to replace
    existing blocks or integrate into a robust writer.
    """
    lines = [f"augmentation occupancies   {atom_index_1based:4d} {len(values):5d}\n"]

    for i in range(0, len(values), values_per_line):
        chunk = values[i : i + values_per_line]
        lines.append(" ".join(f"{x: .10E}" for x in chunk) + "\n")

    return "".join(lines)


def predicted_aug_blocks_text(
    y_total_sanvito: torch.Tensor,
    atomic_numbers: torch.Tensor,
    y_mag_sanvito: torch.Tensor | None = None,
) -> str:
    """
    Produce VASP-like augmentation blocks.

    If y_mag_sanvito is provided, writes total blocks first, then magnetization blocks.
    """
    blocks = []

    total_np = y_total_sanvito.detach().cpu().numpy()

    for i, z in enumerate(atomic_numbers.tolist()):
        schema = Z_TO_SCHEMA[int(z)]
        vals = total_np[i, :schema]
        blocks.append(format_aug_block(i + 1, vals))

    if y_mag_sanvito is not None:
        mag_np = y_mag_sanvito.detach().cpu().numpy()

        for i, z in enumerate(atomic_numbers.tolist()):
            schema = Z_TO_SCHEMA[int(z)]
            vals = mag_np[i, :schema]
            blocks.append(format_aug_block(i + 1, vals))

    return "".join(blocks)

# ----------------------------
# Main routines
# ----------------------------

@torch.no_grad()
def run_prediction(
    model_path: str,
    chgcar_path: str,
    output_aug_txt: str | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    stats_path: str | None = None,
):
    # Load structure and CHGCAR.
    atoms, atomic_numbers_np, positions_np, cell_np, pbc_np = load_structure_from_chgcar(chgcar_path)
    chgcar = Chgcar.from_file(chgcar_path)

    atomic_numbers = torch.tensor(atomic_numbers_np, dtype=torch.long, device=device)
    positions = torch.tensor(positions_np, dtype=torch.float32, device=device)
    cell = torch.tensor(cell_np, dtype=torch.float32, device=device)
    pbc = torch.tensor(pbc_np, dtype=torch.bool, device=device)

    # Load model.
    model = torch.load(model_path, map_location=device)
    model.eval()

    # Build batch.
    # In production, replace this with MACE's graph-building Batch.
    batch = SimpleBatch(
        atomic_numbers=atomic_numbers,
        positions=positions,
        cell=cell,
        pbc=pbc,
    )

    # Model returns standardized e3nn-order padded predictions.
    out = model(batch, output_order="e3nn")

    # De-standardize BEFORE converting to Sanvito/CHGCAR space, so standardized
    # coefficients never reach a CHGCAR (see paw_stats.py / plan §4). Local import
    # avoids a circular dependency with paw_stats.
    total_e3nn = out["paw_total_padded"]
    mag_e3nn = out["paw_mag_padded"]
    if stats_path is not None:
        from paw_stats import PAWStats, de_standardize

        paw_stats = PAWStats.load(stats_path)
        total_e3nn = de_standardize(total_e3nn, atomic_numbers, "total", paw_stats)
        mag_e3nn = de_standardize(mag_e3nn, atomic_numbers, "mag", paw_stats)

    y_total_sanvito = e3nn_to_sanvito_with_basis_padded(
        total_e3nn,
        atomic_numbers,
    )

    y_mag_sanvito = e3nn_to_sanvito_with_basis_padded(
        mag_e3nn,
        atomic_numbers,
    )

    if output_aug_txt is not None:
        txt = predicted_aug_blocks_text(
            y_total_sanvito,
            atomic_numbers,
            y_mag_sanvito=y_mag_sanvito,
        )
        Path(output_aug_txt).write_text(txt)

    return {
        "total": y_total_sanvito,
        "mag": y_mag_sanvito,
    }

def build_training_example_from_chgcar_dual(chgcar_path: str, target_order: str = "e3nn"):
    """
    Returns:
      batch_stub
      targets dict:
        total_target, total_mask
        mag_target, mag_mask
        has_mag
    """
    structure, atomic_numbers_np, positions_np, cell_np, pbc_np = load_structure_from_chgcar(chgcar_path)

    aug = parse_aug_channels_from_file(chgcar_path, atomic_numbers_np)

    total_sanvito, total_mask_sanvito = pack_aug_padded_sanvito(
        aug["total"],
        atomic_numbers_np,
    )

    mag_sanvito, mag_mask_sanvito, has_mag = pack_optional_aug_padded_sanvito(
        aug["mag"],
        atomic_numbers_np,
    )

    atomic_numbers = torch.tensor(atomic_numbers_np, dtype=torch.long)

    if target_order == "sanvito":
        total_target, total_mask = total_sanvito, total_mask_sanvito
        mag_target, mag_mask = mag_sanvito, mag_mask_sanvito

    elif target_order == "e3nn":
        total_target, total_mask = sanvito_to_e3nn_with_basis_padded(
            total_sanvito,
            total_mask_sanvito,
            atomic_numbers,
        )

        if has_mag:
            mag_target, mag_mask = sanvito_to_e3nn_with_basis_padded(
                mag_sanvito,
                mag_mask_sanvito,
                atomic_numbers,
            )
        else:
            mag_target, mag_mask = mag_sanvito, mag_mask_sanvito

    else:
        raise ValueError(f"Unknown target_order={target_order}")

    batch_stub = SimpleBatch(
        atomic_numbers=atomic_numbers,
        positions=torch.tensor(positions_np, dtype=torch.float32),
        cell=torch.tensor(cell_np, dtype=torch.float32),
        pbc=torch.tensor(pbc_np, dtype=torch.bool),
    )

    targets = {
        "total_target": total_target,
        "total_mask": total_mask,
        "mag_target": mag_target,
        "mag_mask": mag_mask,
        "has_mag": has_mag,
    }

    return batch_stub, targets
def build_training_example_from_chgcar(chgcar_path: str, target_order: str = "e3nn"):
    batch_stub, targets = build_training_example_from_chgcar_dual(
        chgcar_path,
        target_order=target_order,
    )
    return batch_stub, targets["total_target"], targets["total_mask"]


def _atomic_numbers_from_chgcar_header(lines: list[str]) -> np.ndarray:
    """
    Atomic numbers in POSCAR/CHGCAR atom order, read straight from the header.

    Reproduces pymatgen's `[site.specie.Z for site in Chgcar.structure]` exactly:
    the structure is built from the POSCAR block as (element_0 x count_0,
    element_1 x count_1, ...) in listed order, and Z comes from the same
    pymatgen Element table. This avoids parsing the (huge) charge-density grid.

    VASP5 CHGCAR header layout (fixed line offsets):
      0 comment | 1 scale | 2-4 lattice | 5 element symbols | 6 counts
    """
    if len(lines) < 7:
        raise ValueError("CHGCAR header too short to contain a POSCAR block")
    symbols = lines[5].split()
    counts_tok = lines[6].split()
    # A VASP4 CHGCAR omits the symbols line, so line 5 is the integer counts and the
    # elements are only in the POTCAR. pymatgen would need the POTCAR too; we can't
    # map elements from the header alone, so refuse (caller skips / falls back).
    if not symbols or all(t.lstrip("-").isdigit() for t in symbols):
        raise ValueError("CHGCAR has no element-symbol line (VASP4 format); "
                         "cannot resolve elements from header alone")
    counts = [int(t) for t in counts_tok]
    if len(counts) != len(symbols):
        raise ValueError(f"CHGCAR header symbol/count mismatch: "
                         f"{len(symbols)} symbols vs {len(counts)} counts")
    z_by_symbol = {s: Element(s).Z for s in set(symbols)}
    z_list: List[int] = []
    for sym, n in zip(symbols, counts):
        z_list.extend([z_by_symbol[sym]] * n)
    return np.asarray(z_list, dtype=int)


def build_stats_example_from_chgcar(chgcar_path: str, target_order: str = "e3nn"):
    """
    Lightweight loader for STATISTICS ONLY.

    Produces byte-for-byte the same `atomic_numbers`, `total_target`, `mag_target`
    and `has_mag` as build_training_example_from_chgcar_dual, but skips pymatgen's
    full charge-density grid parse (and the .lz4 tempfile decompress + the second
    file read): for stats we never use positions/cell/pbc or the density grid, only
    atomic numbers and the augmentation-occupancy blocks. Reads the file text once.

    Returns (atomic_numbers, targets) where targets has keys
    total_target / mag_target / has_mag (no masks -- stats don't use them).
    """
    lines = read_text_maybe_lz4(chgcar_path)
    atomic_numbers_np = _atomic_numbers_from_chgcar_header(lines)

    aug = parse_aug_channels_from_file(chgcar_path, atomic_numbers_np, lines=lines)

    total_sanvito, total_mask_sanvito = pack_aug_padded_sanvito(
        aug["total"],
        atomic_numbers_np,
    )
    mag_sanvito, mag_mask_sanvito, has_mag = pack_optional_aug_padded_sanvito(
        aug["mag"],
        atomic_numbers_np,
    )

    atomic_numbers = torch.tensor(atomic_numbers_np, dtype=torch.long)

    if target_order == "sanvito":
        total_target = total_sanvito
        mag_target = mag_sanvito

    elif target_order == "e3nn":
        total_target, _ = sanvito_to_e3nn_with_basis_padded(
            total_sanvito,
            total_mask_sanvito,
            atomic_numbers,
        )
        if has_mag:
            mag_target, _ = sanvito_to_e3nn_with_basis_padded(
                mag_sanvito,
                mag_mask_sanvito,
                atomic_numbers,
            )
        else:
            mag_target = mag_sanvito

    else:
        raise ValueError(f"Unknown target_order={target_order}")

    targets = {
        "total_target": total_target,
        "mag_target": mag_target,
        "has_mag": has_mag,
    }
    return atomic_numbers, targets
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=False, help="Path to torch-saved PAWMACEModel")
    parser.add_argument("--chgcar", type=str, required=True)
    parser.add_argument("--out_aug_txt", type=str, default=None)
    parser.add_argument("--mode", type=str, choices=["predict", "inspect"], default="inspect")
    args = parser.parse_args()

    if args.mode == "inspect":
        batch, y, mask = build_training_example_from_chgcar(args.chgcar, target_order="e3nn")
        print("Atomic numbers:", batch.atomic_numbers.tolist())
        print("Target padded shape:", tuple(y.shape))
        print("Valid coeffs per atom:", mask.sum(dim=1).tolist())
        return

    if args.mode == "predict":
        if args.model is None:
            raise ValueError("--model is required for predict mode")
        y_pred = run_prediction(args.model, args.chgcar, args.out_aug_txt)
        print("Predicted total augmentation:", tuple(y_pred["total"].shape))
        print("Predicted mag augmentation:", tuple(y_pred["mag"].shape))


if __name__ == "__main__":
    main()