# paw_mace_model.py
from __future__ import annotations

import os
# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 defaults
# weights_only=True and rejects them. Match the vendored mace convention so this
# module imports standalone (e.g. `python paw_mace_model.py`). Set before e3nn.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
from e3nn import o3


# ----------------------------
# PAW schema definitions
# ----------------------------

SCHEMA_L_CHANNELS: Dict[int, List[int]] = {
    15:  [0, 0, 1],
    33:  [0, 0, 1, 1],
    78:  [0, 0, 1, 1, 2],
    138: [0, 0, 1, 1, 2, 2],
    390: [0, 0, 1, 1, 2, 2, 3, 3],
}

SCHEMA_IRREPS: Dict[int, str] = {
    15:  "4x0e + 2x1o + 1x2e",
    33:  "6x0e + 4x1o + 3x2e",
    78:  "7x0e + 6x1o + 6x2e + 2x3o + 1x4e",
    138: "9x0e + 8x1o + 10x2e + 4x3o + 3x4e",
    390: "12x0e + 12x1o + 17x2e + 12x3o + 10x4e + 4x5o + 3x6e"
}


# Atomic-number -> PAW coefficient count.
# You gave this mapping; I flatten the [138] style into int.
Z_TO_SCHEMA: Dict[int, int] = {
    65: 138, 31: 138, 27: 138, 40: 138, 50: 138, 23: 138,
    5: 33, 8: 33, 42: 138, 35: 78, 3: 33, 25: 138,
    38: 138, 57: 390, 30: 138, 12: 33, 73: 138, 29: 138,
    37: 78, 75: 138, 16: 33, 14: 33, 13: 33, 28: 138,
    26: 138, 15: 33, 7: 33, 41: 138, 24: 138, 51: 78,
    9: 33, 68: 138, 62: 138, 48: 138, 47: 138, 78: 138,
    22: 138, 32: 138, 39: 138, 21: 138, 49: 138, 69: 138,
    46: 138, 11: 33, 80: 138, 83: 78, 60: 138, 81: 138,
    52: 78, 74: 138, 20: 138, 1: 15, 17: 33, 58: 390,
    34: 78, 56: 138, 59: 138, 19: 78, 79: 138, 6: 33,
    92: 390, 53: 78, 44: 138, 67: 138, 45: 138, 33: 78,
    55: 78, 72: 138, 63: 390, 77: 138, 66: 138, 82: 138,
    64: 390, 90: 390, 71: 138, 91: 390, 4: 33, 43: 138,
    94: 390, 61: 138, 93: 390, 76: 138, 89: 390, 54: 15,
    36: 15, 2: 15, 10: 33, 18: 15,
}


def expected_dim(schema: int) -> int:
    return o3.Irreps(SCHEMA_IRREPS[schema]).dim


for _schema in SCHEMA_IRREPS:
    assert expected_dim(_schema) == _schema, (_schema, expected_dim(_schema))


# ----------------------------
# Permutation utilities
# ----------------------------

def build_sanvito_blocks(l_channels: List[int]):
    """
    Sanvito/CHGCAR interpretation:
      pair-major -> L-major -> M=-L,...,+L

    Returns list of blocks in CHGCAR/Sanvito flat order.
    """
    blocks = []
    pos = 0

    for i, l1 in enumerate(l_channels):
        for j, l2 in enumerate(l_channels):
            if i <= j:
                for L in range(abs(l1 - l2), l1 + l2 + 1, 2):
                    n = 2 * L + 1
                    blocks.append(
                        {
                            "pair": (i, j),
                            "l1": l1,
                            "l2": l2,
                            "L": L,
                            "M": list(range(-L, L + 1)),
                            "sanvito_slice": slice(pos, pos + n),
                        }
                    )
                    pos += n

    return blocks


def build_e3nn_slices(blocks):
    """
    e3nn grouped order:
      all copies of L=0, then L=1, ...
      within each L, preserve the order in which blocks appeared in Sanvito order.
    """
    pos = 0
    e3nn_slices = {}

    for L in sorted({b["L"] for b in blocks}):
        for b in [bb for bb in blocks if bb["L"] == L]:
            n = 2 * L + 1
            key = (b["pair"], b["L"])
            e3nn_slices[key] = slice(pos, pos + n)
            pos += n

    return e3nn_slices


def build_permutations(schema: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      e3nn_to_sanvito: y_sanvito = y_e3nn[..., e3nn_to_sanvito]
      sanvito_to_e3nn: y_e3nn = y_sanvito[..., sanvito_to_e3nn]
    """
    l_channels = SCHEMA_L_CHANNELS[schema]
    blocks = build_sanvito_blocks(l_channels)
    e3_slices = build_e3nn_slices(blocks)

    total = sum(2 * b["L"] + 1 for b in blocks)
    assert total == schema

    e3nn_to_sanvito = torch.empty(total, dtype=torch.long)

    for b in blocks:
        key = (b["pair"], b["L"])
        san = b["sanvito_slice"]
        e3 = e3_slices[key]

        # Assumes both conventions use M=-L,...,+L inside a block.
        e3nn_to_sanvito[san] = torch.arange(e3.start, e3.stop)

    sanvito_to_e3nn = torch.empty_like(e3nn_to_sanvito)
    sanvito_to_e3nn[e3nn_to_sanvito] = torch.arange(total)

    return e3nn_to_sanvito, sanvito_to_e3nn


PERMS = {s: build_permutations(s) for s in SCHEMA_L_CHANNELS}

def irrep_copy_slices(irreps: o3.Irreps) -> List[Tuple[int, slice, o3.Irrep]]:
    """
    Return one entry per irrep copy.

    Example:
      6x0e + 4x1o + 3x2e

    returns 13 entries:
      6 scalar slices of length 1
      4 vector slices of length 3
      3 tensor slices of length 5

    Each tuple is:
      (copy_index, coefficient_slice, irrep)
    """
    out = []
    pos = 0
    copy_idx = 0

    for mul, ir in irreps:
        dim = ir.dim
        for _ in range(mul):
            sl = slice(pos, pos + dim)
            out.append((copy_idx, sl, ir))
            pos += dim
            copy_idx += 1

    assert pos == irreps.dim
    return out


SCHEMA_COPY_SLICES = {
    schema: irrep_copy_slices(o3.Irreps(irreps))
    for schema, irreps in SCHEMA_IRREPS.items()
}

SCHEMA_NUM_COPIES = {
    schema: len(SCHEMA_COPY_SLICES[schema])
    for schema in SCHEMA_IRREPS
}

MAX_SCHEMA_COPIES = max(SCHEMA_NUM_COPIES.values())
# ----------------------------
# PAW heads
# ----------------------------

class PAWIrrepHead(nn.Module):
    """
    Schema-specific equivariant linear head.

    This requires hidden_irreps to contain enough angular content to linearly
    produce the requested output irreps. If the hidden features only go up to l=3
    and you need L=6, use PAWTensorProductHead below.
    """

    def __init__(self, hidden_irreps: str, out_irreps: str):
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.out_irreps = o3.Irreps(out_irreps)
        self.linear = o3.Linear(self.hidden_irreps, self.out_irreps)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h)


class PAWTensorProductHead(nn.Module):
    """
    More expressive readout.

    It first projects hidden features to seed irreps, then forms h_seed ⊗ h_seed,
    and linearly maps to the desired PAW output irreps.

    This lets a hidden/seed representation up to l=3 generate outputs up to L=6,
    because 3 ⊗ 3 contains L=0,...,6.
    """

    def __init__(
        self,
        hidden_irreps: str,
        out_irreps: str,
        seed_irreps: str = "32x0e + 32x1o + 24x2e + 16x3o",
    ):
        super().__init__()
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.seed_irreps = o3.Irreps(seed_irreps)
        self.out_irreps = o3.Irreps(out_irreps)

        self.to_seed = o3.Linear(self.hidden_irreps, self.seed_irreps)

        # TensorSquare = the symmetric square Sym^2(seed). This matches the
        # physical target (D_ij = sum_n f_n c_n ⊗ c_n is a symmetric outer
        # product) and drops the antisymmetric self-couplings that
        # FullTensorProduct would compute as identically-zero columns
        # (~2x smaller intermediate, same expressiveness — still reaches L=6).
        self.tp = o3.TensorSquare(self.seed_irreps)

        # Keep only irreps needed by the final output, then mix to exact multiplicities.
        self.to_out = o3.Linear(self.tp.irreps_out, self.out_irreps)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = self.to_seed(h)
        z = self.tp(s)
        return self.to_out(z)


class MultiSchemaPAWHead(nn.Module):
    """
    Applies the correct PAW head based on atom schema.

    This version is zero-inflation aware:

      value head:
        predicts dense PAW coefficient values in e3nn grouped order.

      gate head:
        predicts one scalar gate per irrep copy.
        The same scalar gate multiplies all components in that irrep copy.

    Final e3nn-order output:
        y = sigmoid(gate) * value

    The value head predicts a standardized residual (targets are standardized
    per irrep copy in the data pipeline; see paw_stats.py). Predictions are
    de-standardized before any conversion back to Sanvito/CHGCAR space.

    This is equivariance-safe because each gate is a scalar multiplying a whole irrep copy.
    """

    def __init__(
        self,
        hidden_irreps: str,
        use_tensor_product_for_high_L: bool = True,
    ):
        super().__init__()

        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.max_dim = 390
        self.max_copies = MAX_SCHEMA_COPIES

        value_heads = {}
        gate_heads = {}

        for schema, out_irreps in SCHEMA_IRREPS.items():
            if use_tensor_product_for_high_L:
                value_heads[str(schema)] = PAWTensorProductHead(
                    hidden_irreps,
                    out_irreps,
                )
            else:
                value_heads[str(schema)] = PAWIrrepHead(
                    hidden_irreps,
                    out_irreps,
                )

            n_copies = SCHEMA_NUM_COPIES[schema]

            # One scalar gate logit per irrep copy.
            # This is invariant/equivariant-safe because output is 0e.
            gate_heads[str(schema)] = o3.Linear(
                self.hidden_irreps,
                o3.Irreps(f"{n_copies}x0e"),
            )

        self.heads = nn.ModuleDict(value_heads)
        self.gate_heads = nn.ModuleDict(gate_heads)

    def _apply_copy_gates(
            self,
            y: torch.Tensor,
            gate_logits: torch.Tensor,
            schema: int,
    ) -> torch.Tensor:
        """
        y:            [n_schema_atoms, schema_dim]
        gate_logits:  [n_schema_atoms, n_irrep_copies]

        Multiplies each whole irrep copy by one sigmoid gate.

        Important:
          This implementation avoids in-place slice assignment because that can
          break PyTorch autograd when y is produced by tensor products / linear
          equivariant layers.
        """
        gates = torch.sigmoid(gate_logits)

        chunks = []

        for copy_idx, sl, _ir in SCHEMA_COPY_SLICES[schema]:
            block = y[:, sl]
            gate = gates[:, copy_idx: copy_idx + 1]
            chunks.append(block * gate)

        return torch.cat(chunks, dim=-1)

    def forward(
        self,
        h: torch.Tensor,
        atomic_numbers: torch.Tensor,
        output_order: str = "sanvito",
    ):
        """
        h: [n_atoms, hidden_dim], equivariant hidden features from MACE backbone.
        atomic_numbers: [n_atoms]

        output_order:
          "e3nn"    -> grouped by irreps
          "sanvito" -> pair-major/L-major/M-major by simple permutation.
                       For basis-aware CHGCAR writing, prefer converting outside
                       with e3nn_to_sanvito_with_basis_padded.

        Returns:
          y_pad:          [n_atoms, 390]
          mask:           [n_atoms, 390]
          ragged:         dict schema -> (atom_indices, prediction)
          gate_logits_pad:[n_atoms, MAX_SCHEMA_COPIES]
          gate_mask:      [n_atoms, MAX_SCHEMA_COPIES]
        """
        device = h.device
        n_atoms = h.shape[0]

        y_pad = h.new_zeros((n_atoms, self.max_dim))
        mask = torch.zeros((n_atoms, self.max_dim), dtype=torch.bool, device=device)

        gate_logits_pad = h.new_zeros((n_atoms, self.max_copies))
        gate_mask = torch.zeros((n_atoms, self.max_copies), dtype=torch.bool, device=device)

        ragged = {}

        schemas = torch.tensor(
            [Z_TO_SCHEMA[int(z.item())] for z in atomic_numbers],
            dtype=torch.long,
            device=device,
        )

        for schema in sorted(SCHEMA_IRREPS):
            idx = torch.where(schemas == schema)[0]
            if idx.numel() == 0:
                continue

            # Value prediction in e3nn order (standardized residual).
            y_e3nn = self.heads[str(schema)](h[idx])

            # Gate logits: one scalar per irrep copy.
            gate_logits = self.gate_heads[str(schema)](h[idx])

            # Apply gates in e3nn order.
            y_e3nn_gated = self._apply_copy_gates(
                y=y_e3nn,
                gate_logits=gate_logits,
                schema=schema,
            )

            if output_order == "e3nn":
                y = y_e3nn_gated

            elif output_order == "sanvito":
                e3nn_to_sanvito, _ = PERMS[schema]
                perm = e3nn_to_sanvito.to(device)
                y = y_e3nn_gated[:, perm]

            else:
                raise ValueError(f"Unknown output_order={output_order}")

            n_copies = SCHEMA_NUM_COPIES[schema]

            y_pad[idx, :schema] = y
            mask[idx, :schema] = True

            gate_logits_pad[idx, :n_copies] = gate_logits
            gate_mask[idx, :n_copies] = True

            ragged[schema] = {
                "atom_indices": idx,
                "y": y,
                "gate_logits": gate_logits,
            }

        return y_pad, mask, ragged, gate_logits_pad, gate_mask
class DualChannelPAWHead(nn.Module):
    """
    Predicts both total and magnetization PAW augmentation coefficients.

    Each channel has:
      - value prediction (standardized residual)
      - irrep-copy gates
    """

    def __init__(
        self,
        hidden_irreps: str,
        use_tensor_product_for_high_L: bool = True,
        share_total_mag_head: bool = False,
    ):
        super().__init__()

        self.total_head = MultiSchemaPAWHead(
            hidden_irreps=hidden_irreps,
            use_tensor_product_for_high_L=use_tensor_product_for_high_L,
        )

        if share_total_mag_head:
            self.mag_head = self.total_head
        else:
            self.mag_head = MultiSchemaPAWHead(
                hidden_irreps=hidden_irreps,
                use_tensor_product_for_high_L=use_tensor_product_for_high_L,
            )

    def forward(
        self,
        h: torch.Tensor,
        atomic_numbers: torch.Tensor,
        output_order: str = "e3nn",
    ):
        (
            total_pad,
            total_schema_mask,
            total_ragged,
            total_gate_logits,
            total_gate_mask,
        ) = self.total_head(
            h=h,
            atomic_numbers=atomic_numbers,
            output_order=output_order,
        )

        (
            mag_pad,
            mag_schema_mask,
            mag_ragged,
            mag_gate_logits,
            mag_gate_mask,
        ) = self.mag_head(
            h=h,
            atomic_numbers=atomic_numbers,
            output_order=output_order,
        )

        return {
            "paw_total_padded": total_pad,
            "paw_total_schema_mask": total_schema_mask,
            "paw_total_ragged": total_ragged,
            "paw_total_gate_logits": total_gate_logits,
            "paw_total_gate_mask": total_gate_mask,

            "paw_mag_padded": mag_pad,
            "paw_mag_schema_mask": mag_schema_mask,
            "paw_mag_ragged": mag_ragged,
            "paw_mag_gate_logits": mag_gate_logits,
            "paw_mag_gate_mask": mag_gate_mask,
        }

class PAWMACEModel(nn.Module):
    """
    Wrapper around a MACE-like backbone.

    Your backbone must return per-atom hidden features h with shape:
      [n_atoms, hidden_irreps.dim]

    In official MACE, you will likely modify forward() to return the final
    node_feats before scalar energy readout, or add a hook there.
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_irreps: str,
        use_tensor_product_for_high_L: bool = True,
    ):
        super().__init__()
        self.backbone = backbone
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.paw_head = DualChannelPAWHead(
            hidden_irreps=hidden_irreps,
            use_tensor_product_for_high_L=use_tensor_product_for_high_L,
            share_total_mag_head=False,
        )

    def forward(self, batch, output_order: str = "sanvito"):
        """
        Expected batch fields:
          batch.atomic_numbers: [n_atoms]
          plus whatever your MACE backbone needs.
        """
        # You must adapt this line to your MACE fork.
        # For example, modify MACE forward to return {"node_feats": node_feats}.
        out = self.backbone(batch)

        if isinstance(out, dict):
            h = out["node_feats"]
        else:
            h = out

        out = self.paw_head(
            h=h,
            atomic_numbers=batch.atomic_numbers,
            output_order=output_order,
        )

        # Backward-compatible aliases: total augmentation.
        out["paw_aug_padded"] = out["paw_total_padded"]
        out["paw_aug_mask"] = out["paw_total_schema_mask"]
        out["paw_aug_ragged"] = out["paw_total_ragged"]

        return out


def masked_mse(pred_pad: torch.Tensor, target_pad: torch.Tensor, mask: torch.Tensor):
    diff = pred_pad[mask] - target_pad[mask]
    return torch.mean(diff * diff)


if __name__ == "__main__":
    # Smoke test only, with fake hidden features.
    hidden_irreps = "64x0e + 64x1o + 48x2e + 32x3o + 16x4e + 8x5o + 4x6e"
    head = DualChannelPAWHead(hidden_irreps)

    atomic_numbers = torch.tensor([1, 8, 35, 42, 57])  # schemas 15,33,78,138,390
    h = torch.randn(len(atomic_numbers), o3.Irreps(hidden_irreps).dim)

    out = head(h, atomic_numbers, output_order="sanvito")
    print(out["paw_total_padded"].shape, out["paw_total_schema_mask"].sum(dim=1).tolist())
    print(out["paw_mag_padded"].shape, out["paw_mag_schema_mask"].sum(dim=1).tolist())
    # Expected valid lengths per atom: [15, 33, 78, 138, 390]