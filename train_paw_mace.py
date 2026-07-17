# train_paw_mace.py
from __future__ import annotations

# --- vendored-mace bootstrap -------------------------------------------------
# The vendored package (mace_aug/mace/mace) uses absolute imports internally
# (`from mace.tools ...`), so it must be importable as top-level `mace`; but this
# module uses `from mace.mace.X`. Reconcile both by putting the inner package on
# the path as `mace` and aliasing `mace.mace` -> `mace`. Also sets the e3nn/torch
# weights_only workaround (mace's __init__ does this on import). Idempotent.
import os as _os, sys as _sys
_os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
# The vendored package lives at mace_aug/mace/mace and imports itself as top-level
# `mace` (e.g. `from mace.tools ...`). Put its parent first on sys.path so
# `import mace` binds the inner package, then alias `mace.mace` -> it because this
# module spells imports `from mace.mace.X`. Insert unconditionally so it wins
# regardless of any pre-existing sys.path entry.
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "mace"))
import mace as _mace  # noqa: E402  -> mace_aug/mace/mace
_sys.modules["mace.mace"] = _mace
# --- end bootstrap -----------------------------------------------------------

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from e3nn import o3
from torch.utils.data import Dataset, DataLoader

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import (
        ModelCheckpoint,
        LearningRateMonitor,
        ModelSummary,
    )
    from lightning.pytorch.loggers import WandbLogger
except ImportError:
    pl = None
    ModelCheckpoint = None
    LearningRateMonitor = None
    ModelSummary = None
    WandbLogger = None

from mace.mace.data import AtomicData
from mace.mace.tools.utils import AtomicNumberTable
from mace.mace.modules.models import MACE
from mace.mace.modules import interaction_classes
from mace.mace.modules.wrapper_ops import CuEquivarianceConfig, get_layout

from run_paw_chgcar import (
    build_training_example_from_chgcar_dual,
    predicted_aug_blocks_text,
)
from paw_basis_transform import e3nn_to_sanvito_with_basis_padded
from paw_mace_model import (
    Z_TO_SCHEMA,
    SCHEMA_IRREPS,
    SCHEMA_COPY_SLICES,
    MAX_SCHEMA_COPIES,
    MultiSchemaPAWHead,
)
from paw_moments import moment_regularization_loss, moments_from_coeffs
from paw_stats import PAWStats, compute_paw_stats, standardize, de_standardize


# ----------------------------
# Config utilities
# ----------------------------

def dict_to_namespace(d: Dict[str, Any]) -> SimpleNamespace:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = dict_to_namespace(v)
        elif isinstance(v, list):
            out[k] = [
                dict_to_namespace(x) if isinstance(x, dict) else x
                for x in v
            ]
        else:
            out[k] = v
    return SimpleNamespace(**out)


def namespace_to_dict(ns: Any) -> Any:
    if isinstance(ns, SimpleNamespace):
        return {k: namespace_to_dict(v) for k, v in vars(ns).items()}
    if isinstance(ns, dict):
        return {k: namespace_to_dict(v) for k, v in ns.items()}
    if isinstance(ns, list):
        return [namespace_to_dict(v) for v in ns]
    return ns


def flatten_dict(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_dict(v, key))
        else:
            out[key] = v
    return out


def load_config(config_path: str | Path) -> SimpleNamespace:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        cfg_dict = yaml.safe_load(f)

    if cfg_dict is None:
        raise ValueError(f"Config file is empty: {config_path}")

    cfg = dict_to_namespace(cfg_dict)
    cfg.config_path = str(config_path)
    return cfg


def str_to_bool_or_auto(x) -> str:
    if isinstance(x, bool):
        return "true" if x else "false"
    x = str(x).lower().strip()
    if x not in {"auto", "true", "false"}:
        raise ValueError(f"Expected auto/true/false, got {x}")
    return x


def should_use_hpc_paths(cfg: SimpleNamespace) -> bool:
    mode = str_to_bool_or_auto(getattr(cfg.runtime, "use_hpc_paths", "auto"))
    if mode == "true":
        return True
    if mode == "false":
        return False
    return torch.cuda.is_available()


def apply_runtime_paths(cfg: SimpleNamespace) -> SimpleNamespace:
    use_hpc = should_use_hpc_paths(cfg)
    cfg.runtime.is_hpc = use_hpc

    if use_hpc:
        cfg.project.effective_data_dir = cfg.project.hpc_data_dir
        cfg.project.effective_out_dir = cfg.project.hpc_out_dir
    else:
        cfg.project.effective_data_dir = cfg.project.data_dir
        cfg.project.effective_out_dir = cfg.project.out_dir

    return cfg


def make_project_name_from_config(cfg: SimpleNamespace) -> str:
    base = getattr(cfg.project, "base_name", "paw-mace-augmentation")
    split_name = getattr(cfg.project, "split_name", None)

    if split_name is None or str(split_name).strip() == "":
        return base

    return f"{base}-{split_name}"


def make_run_name_from_config(cfg: SimpleNamespace) -> str:
    channel = cfg.data.augmentation_channel
    loss_name = cfg.loss.name

    gate_weight = getattr(cfg.loss, "gate_weight", 0.0)
    gate_tag = f"g{gate_weight:g}" if gate_weight > 0.0 else "nogate"

    name = (
        f"{channel}_{loss_name}_{gate_tag}"
        f"_w{cfg.model.hidden_width}"
        f"_l{cfg.model.max_ell}"
        f"_r{cfg.model.r_max:g}"
        f"_i{cfg.model.num_interactions}"
        f"_c{cfg.model.correlation}"
        f"_n{cfg.model.avg_num_neighbors:g}"
        f"_seed{cfg.seed}"
    )

    return name.replace(".", "p")


def apply_auto_names(cfg: SimpleNamespace) -> SimpleNamespace:
    project_name = make_project_name_from_config(cfg)
    run_name = make_run_name_from_config(cfg)

    if not hasattr(cfg.project, "name") or str(cfg.project.name).lower() == "auto":
        cfg.project.name = project_name

    if str(getattr(cfg.project, "run_name", "auto")).lower() == "auto":
        cfg.project.run_name = run_name

    if getattr(cfg.wandb, "project", "auto") is None or str(cfg.wandb.project).lower() == "auto":
        cfg.wandb.project = project_name

    if getattr(cfg.wandb, "name", "auto") is None or str(cfg.wandb.name).lower() == "auto":
        cfg.wandb.name = run_name

    return cfg


def hidden_irreps_from_width(width: int, max_ell: int) -> str:
    terms = []
    for ell in range(max_ell + 1):
        parity = "e" if ell % 2 == 0 else "o"
        terms.append(f"{int(width)}x{ell}{parity}")
    return " + ".join(terms)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------
# Files / splits
# ----------------------------

def material_id_from_path(path: str | Path) -> str:
    name = Path(path).name
    for suffix in [
        ".chgcar.lz4",
        ".CHGCAR.lz4",
        ".chgcar",
        ".CHGCAR",
        ".vasp",
        ".lz4",
    ]:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name

def material_id_from_path(path: str | Path) -> str:
    name = Path(path).name
    for suffix in [
        ".chgcar.lz4",
        ".CHGCAR.lz4",
        ".chgcar",
        ".CHGCAR",
        ".vasp",
        ".lz4",
    ]:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def find_chgcars(data_dir: str | Path) -> List[Path]:
    """
    Find CHGCAR-like files.

    Uses recursive search because some HPC datasets are not always perfectly flat.
    """
    data_dir = Path(data_dir)

    patterns = [
        "*.chgcar",
        "*.CHGCAR",
        "*.chgcar.lz4",
        "*.CHGCAR.lz4",
        "*CHGCAR*",
        "*.vasp",
    ]

    files = []
    for pat in patterns:
        files.extend(data_dir.glob(pat))
        files.extend(data_dir.rglob(pat))

    files = sorted(set(p for p in files if p.is_file()))

    if not files:
        raise FileNotFoundError(f"No CHGCAR-like files found in {data_dir}")

    return files


def load_split_json(split_file: str | Path) -> Dict[str, List[str]]:
    with open(split_file, "r") as f:
        split = json.load(f)

    for key in ["train", "validation", "test"]:
        if key not in split:
            raise ValueError(f"Split file {split_file} missing key '{key}'")

    return split


def build_material_file_index(data_dir: str | Path) -> Dict[str, Path]:
    files = find_chgcars(data_dir)

    file_index = {}
    duplicates = {}

    for p in files:
        mid = material_id_from_path(p)

        if mid in file_index:
            duplicates.setdefault(mid, []).append(p)
            continue

        file_index[mid] = p

    if duplicates:
        print(f"Warning: found {len(duplicates)} duplicate material IDs. Keeping first occurrence.")
        for mid, paths in list(duplicates.items())[:10]:
            print(f"  duplicate {mid}: kept {file_index[mid]}, ignored {paths[:3]}")

    print(f"Indexed {len(file_index)} CHGCAR-like files in {data_dir}")

    return file_index


def files_from_split_ids(
    file_index: Dict[str, Path],
    split_ids: List[str],
    split_name: str,
    strict: bool = False,
):
    files = []
    missing = []

    for x in split_ids:
        mid = material_id_from_path(x)

        if mid in file_index:
            files.append(file_index[mid])
        else:
            missing.append(mid)

    if missing:
        msg = (
            f"{split_name}: skipping {len(missing)} missing IDs. "
            f"First missing: {missing[:10]}"
        )

        if strict:
            raise FileNotFoundError(msg)

        print("Warning:", msg)

    return files, missing


def get_train_val_test_files(cfg: SimpleNamespace):
    """
    HPC/GPU:
      use split JSON, but skip split IDs that cannot be resolved.

    Local CPU:
      ignore split JSON and use on-the-fly element-covered split.
    """
    use_json_split = (
        bool(cfg.runtime.is_hpc)
        and bool(getattr(cfg.data, "use_split_file_on_hpc", True))
    )

    if use_json_split:
        split_file = Path(cfg.data.split_file)
        split = load_split_json(split_file)

        strict = bool(getattr(cfg.data, "strict_split_ids", False))
        file_index = build_material_file_index(cfg.project.effective_data_dir)

        train_files, train_missing = files_from_split_ids(
            file_index,
            split["train"],
            "train",
            strict=strict,
        )
        val_files, val_missing = files_from_split_ids(
            file_index,
            split["validation"],
            "validation",
            strict=strict,
        )
        test_files, test_missing = files_from_split_ids(
            file_index,
            split["test"],
            "test",
            strict=strict,
        )

        missing = {
            "train": train_missing,
            "validation": val_missing,
            "test": test_missing,
        }

        print(f"Using split file: {split_file}")
        print(
            f"  train={len(train_files)} / {len(split['train'])} "
            f"validation={len(val_files)} / {len(split['validation'])} "
            f"test={len(test_files)} / {len(split['test'])}"
        )

        if len(train_files) == 0:
            raise RuntimeError("No train files resolved from split.")
        if len(val_files) == 0:
            raise RuntimeError("No validation files resolved from split.")
        if len(test_files) == 0:
            print("Warning: no test files resolved from split; test/export will be skipped.")

        return train_files, val_files, test_files, True, missing

    files = find_chgcars(cfg.project.effective_data_dir)
    print("Using local on-the-fly element-covered split.")
    return files, None, None, False, {"train": [], "validation": [], "test": []}


def make_element_covered_split(dataset: Dataset, val_fraction: float, seed: int = 42):
    rng = random.Random(seed)
    n = len(dataset)
    all_indices = list(range(n))

    elem_sets = []
    global_counts = {}

    for idx in all_indices:
        item = dataset[idx]
        elems = set(int(z) for z in item["atomic_numbers"].tolist())
        elem_sets.append(elems)

        for z in elems:
            global_counts[z] = global_counts.get(z, 0) + 1

    target_n_val = max(1, int(round(n * val_fraction)))

    candidate_val = []
    for idx, elems in enumerate(elem_sets):
        if all(global_counts[z] >= 2 for z in elems):
            candidate_val.append(idx)

    rng.shuffle(candidate_val)

    val_indices = []
    train_indices = set(all_indices)
    train_elem_counts = dict(global_counts)

    for idx in candidate_val:
        if len(val_indices) >= target_n_val:
            break

        elems = elem_sets[idx]
        can_move = all(train_elem_counts[z] - 1 >= 1 for z in elems)

        if can_move:
            val_indices.append(idx)
            train_indices.remove(idx)
            for z in elems:
                train_elem_counts[z] -= 1

    if len(val_indices) == 0:
        raise RuntimeError(
            "Could not create element-covered split. Use split JSON or more data."
        )

    train_indices = sorted(train_indices)
    val_indices = sorted(val_indices)

    print("Element-covered split:")
    print(f"  train={len(train_indices)} val={len(val_indices)}")

    return train_indices, val_indices


# ----------------------------
# Dataset / collate
# ----------------------------

class PAWCHGCARDataset(Dataset):
    def __init__(
        self,
        files: List[Path],
        target_order: str = "e3nn",
        target_channel: str = "total",
        stats: "PAWStats | None" = None,
    ):
        self.files = list(files)
        self.target_order = target_order
        self.target_channel = target_channel
        # When set, targets are standardized per irrep copy (see paw_stats.py). The
        # model then predicts a unit-scale residual; predictions are de-standardized
        # at every writeback / Sanvito-conversion site.
        self.stats = stats

        if target_channel not in {"total", "mag"}:
            raise ValueError(f"target_channel must be total or mag, got {target_channel}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        path = str(self.files[idx])

        batch_stub, targets = build_training_example_from_chgcar_dual(
            path,
            target_order=self.target_order,
        )

        total_target = targets["total_target"].float()
        total_mask = targets["total_mask"].bool()
        mag_target = targets["mag_target"].float()
        mag_mask = targets["mag_mask"].bool()

        if self.target_channel == "total":
            target = total_target
            mask = total_mask
        else:
            target = mag_target
            mask = mag_mask

        atomic_numbers = batch_stub.atomic_numbers.long()

        # Physical (pre-standardization) target: used for de-standardization checks
        # and, crucially, for gate-activity targets (zero-ness is a physical
        # property; standardizing 0e copies shifts their zeros).
        target_phys = target
        if self.stats is not None:
            target = standardize(target, atomic_numbers, self.target_channel, self.stats)

        return {
            "path": path,
            "material_id": material_id_from_path(path),

            "atomic_numbers": atomic_numbers,
            "positions": batch_stub.positions.float(),
            "cell": batch_stub.cell.float(),
            "pbc": batch_stub.pbc.bool(),

            "target": target,
            "target_phys": target_phys,
            "mask": mask,
            "has_mag": torch.tensor(bool(targets["has_mag"]), dtype=torch.bool),
        }


def collate_mace_graphs(items: List[Dict], z_table: AtomicNumberTable, r_max: float):
    if len(items) != 1:
        raise ValueError("Current collate supports batch_size=1 only.")

    item = items[0]

    from mace.mace.data import Configuration

    atomic_numbers_np = item["atomic_numbers"].cpu().numpy().astype(np.int64)
    positions_np = item["positions"].cpu().numpy().astype(np.float64)
    cell_np = item["cell"].cpu().numpy().astype(np.float64)
    pbc_tuple = tuple(bool(x) for x in item["pbc"].cpu().numpy().tolist())

    n_atoms = atomic_numbers_np.shape[0]

    config = Configuration(
        atomic_numbers=atomic_numbers_np,
        positions=positions_np,
        properties={
            "energy": np.array(0.0, dtype=np.float64),
            "forces": np.zeros((n_atoms, 3), dtype=np.float64),
        },
        property_weights={
            "energy": 0.0,
            "forces": 0.0,
        },
        cell=cell_np,
        pbc=pbc_tuple,
        weight=1.0,
        config_type="Default",
        head="Default",
    )

    try:
        batch = AtomicData.from_config(
            config,
            z_table=z_table,
            cutoff=r_max,
            heads=["Default"],
        )
    except TypeError:
        batch = AtomicData.from_config(
            config,
            z_table=z_table,
            cutoff=r_max,
        )

    if "batch" not in batch:
        batch["batch"] = torch.zeros(n_atoms, dtype=torch.long)

    if "ptr" not in batch:
        batch["ptr"] = torch.tensor([0, n_atoms], dtype=torch.long)

    batch["head"] = torch.zeros(1, dtype=torch.long)
    batch["node_heads"] = torch.zeros(n_atoms, dtype=torch.long)

    batch["paths"] = [item["path"]]
    batch["material_ids"] = [item["material_id"]]
    batch["atomic_numbers"] = item["atomic_numbers"]

    batch["target"] = item["target"]
    batch["target_phys"] = item["target_phys"]
    batch["mask"] = item["mask"]
    batch["has_mag"] = item["has_mag"].view(1)

    return batch


# ----------------------------
# Model
# ----------------------------

def build_cueq_config(cfg: SimpleNamespace) -> Optional[CuEquivarianceConfig]:
    """
    Build a CuEquivarianceConfig from cfg.model, or None when disabled.

    cfg.model.enable_cueq: bool (default False)
    cfg.model.cueq_layout: "mul_ir" | "ir_mul" (default "mul_ir")

    "mul_ir" keeps node_feats in e3nn layout so the PAW head needs no bridge;
    "ir_mul" matches the production --only_cueq path and is transposed back to
    mul_ir in MACEBackbone before the head. cueq's torch ops run on CPU (via
    naive/fallback kernels), so this works locally without CUDA — just slowly.
    """
    if not getattr(cfg.model, "enable_cueq", False):
        return None

    layout = getattr(cfg.model, "cueq_layout", "mul_ir")
    config = CuEquivarianceConfig(
        enabled=True,
        layout=layout,
        group="O3_e3nn",
        optimize_all=True,
        conv_fusion=False,
    )
    if not config.enabled:
        # cuequivariance is not installed; __post_init__ disabled it.
        print("WARNING: enable_cueq set but cuequivariance unavailable; using e3nn.")
        return None
    return config


class MACEBackbone(nn.Module):
    def __init__(
        self,
        atomic_numbers: List[int],
        hidden_irreps: str,
        r_max: float,
        max_ell: int,
        num_interactions: int,
        correlation: int,
        avg_num_neighbors: float,
        num_bessel: int = 8,
        num_polynomial_cutoff: int = 5,
        cueq_config: Optional[CuEquivarianceConfig] = None,
    ):
        super().__init__()

        self.atomic_numbers = sorted(set(int(z) for z in atomic_numbers))
        self.z_table = AtomicNumberTable(self.atomic_numbers)
        self.r_max = r_max
        self.hidden_irreps = o3.Irreps(hidden_irreps)
        self.node_feats_irreps = (self.hidden_irreps * num_interactions).simplify()

        self.model = MACE(
            r_max=r_max,
            num_bessel=num_bessel,
            num_polynomial_cutoff=num_polynomial_cutoff,
            max_ell=max_ell,
            interaction_cls=interaction_classes["RealAgnosticResidualInteractionBlock"],
            interaction_cls_first=interaction_classes["RealAgnosticResidualInteractionBlock"],
            num_interactions=num_interactions,
            num_elements=len(self.atomic_numbers),
            hidden_irreps=self.hidden_irreps,
            MLP_irreps=o3.Irreps("64x0e"),
            atomic_energies=np.zeros(len(self.atomic_numbers), dtype=np.float64),
            avg_num_neighbors=avg_num_neighbors,
            atomic_numbers=self.atomic_numbers,
            correlation=correlation,
            gate=torch.nn.functional.silu,
            radial_MLP=[64, 64, 64],
            keep_last_layer_irreps=True,
            cueq_config=cueq_config,
        )

        # The PAW head is pure e3nn and expects mul_ir layout. When cueq runs in
        # ir_mul layout, node_feats come out irrep-dim-major; transpose them back
        # to mul_ir before the head (same bridge MACE uses internally for oeq).
        self._to_mul_ir = None
        if get_layout(cueq_config) == "ir_mul":
            import cuequivariance as cue
            import cuequivariance_torch as cuet

            self._to_mul_ir = cuet.TransposeIrrepsLayout(
                cue.Irreps(cueq_config.group, str(self.node_feats_irreps)),
                source=cue.ir_mul,
                target=cue.mul_ir,
                use_fallback=True,
            )

    def forward(self, batch) -> Dict[str, torch.Tensor]:
        out = self.model(
            batch,
            training=self.training,
            compute_force=False,
            compute_virials=False,
            compute_stress=False,
            compute_displacement=False,
            compute_hessian=False,
            compute_edge_forces=False,
            compute_atomic_stresses=False,
        )

        if "node_feats" not in out:
            raise RuntimeError("MACE did not return node_feats.")

        node_feats = out["node_feats"]
        if self._to_mul_ir is not None:
            node_feats = self._to_mul_ir(node_feats)

        return {"node_feats": node_feats}


class PAWAugModel(nn.Module):
    def __init__(
        self,
        hidden_irreps: str,
        atomic_numbers: List[int],
        target_channel: str,
        r_max: float,
        max_ell: int,
        num_interactions: int,
        correlation: int,
        avg_num_neighbors: float,
        use_tensor_product_for_high_L: bool,
        cueq_config: Optional[CuEquivarianceConfig] = None,
    ):
        super().__init__()

        if target_channel not in {"total", "mag"}:
            raise ValueError(f"target_channel must be total or mag, got {target_channel}")

        self.target_channel = target_channel

        self.backbone = MACEBackbone(
            atomic_numbers=atomic_numbers,
            hidden_irreps=hidden_irreps,
            r_max=r_max,
            max_ell=max_ell,
            num_interactions=num_interactions,
            correlation=correlation,
            avg_num_neighbors=avg_num_neighbors,
            cueq_config=cueq_config,
        )

        self.paw_head = MultiSchemaPAWHead(
            hidden_irreps=str(self.backbone.node_feats_irreps),
            use_tensor_product_for_high_L=use_tensor_product_for_high_L,
        )

    def forward(self, batch, output_order: str = "e3nn") -> Dict[str, torch.Tensor]:
        h = self.backbone(batch)["node_feats"]

        y, schema_mask, ragged, gate_logits, gate_mask = self.paw_head(
            h=h,
            atomic_numbers=batch["atomic_numbers"],
            output_order=output_order,
        )

        return {
            "paw_padded": y,
            "paw_schema_mask": schema_mask,
            "paw_ragged": ragged,
            "paw_gate_logits": gate_logits,
            "paw_gate_mask": gate_mask,
        }


# ----------------------------
# Loss / metrics
# ----------------------------

def masked_mse_loss(pred, target, mask):
    if not mask.any():
        return pred.new_tensor(0.0)
    return (((pred - target) ** 2) * mask.float()).sum() / mask.float().sum()


def masked_mae(pred, target, mask):
    if not mask.any():
        return pred.new_tensor(0.0)
    return ((pred - target).abs() * mask.float()).sum() / mask.float().sum()


def masked_huber_loss(pred, target, mask, delta=1.0):
    if not mask.any():
        return pred.new_tensor(0.0)

    err = pred - target
    abs_err = err.abs()
    quad = torch.minimum(abs_err, torch.tensor(delta, device=pred.device, dtype=pred.dtype))
    lin = abs_err - quad
    elem = 0.5 * quad * quad + delta * lin

    return (elem * mask.float()).sum() / mask.float().sum()


def masked_bce_with_logits(logits, target, mask):
    if not mask.any():
        return logits.new_tensor(0.0)

    elem = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        target,
        reduction="none",
    )

    return (elem * mask.float()).sum() / mask.float().sum()


def masked_error_stats(pred, target, mask):
    valid_err = (pred - target)[mask]

    if valid_err.numel() == 0:
        z = pred.new_tensor(0.0)
        return {"mae": z, "rmse": z, "maxae": z}

    abs_err = valid_err.abs()

    return {
        "mae": abs_err.mean(),
        "rmse": torch.sqrt((valid_err ** 2).mean()),
        "maxae": abs_err.max(),
    }


def relative_mae_by_atom(pred, target, mask, eps: float = 1e-8):
    abs_err = (pred - target).abs() * mask.float()
    abs_tgt = target.abs() * mask.float()

    mae = abs_err.sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)
    scale = abs_tgt.sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)

    return (mae / (scale + eps)).mean()


def make_irrep_copy_activity_targets(
    target: torch.Tensor,
    mask: torch.Tensor,
    atomic_numbers: torch.Tensor,
    threshold: float = 1e-6,
    max_copies: int = MAX_SCHEMA_COPIES,
):
    device = target.device
    dtype = target.dtype
    n_atoms = target.shape[0]

    gate_target = torch.zeros((n_atoms, max_copies), dtype=dtype, device=device)
    gate_mask = torch.zeros((n_atoms, max_copies), dtype=torch.bool, device=device)

    for i, z in enumerate(atomic_numbers.tolist()):
        schema = Z_TO_SCHEMA[int(z)]

        for copy_idx, sl, _ir in SCHEMA_COPY_SLICES[schema]:
            valid = mask[i, sl]
            if not valid.any():
                continue

            block = target[i, sl][valid]
            gate_target[i, copy_idx] = (block.norm() > threshold).to(dtype)
            gate_mask[i, copy_idx] = True

    return gate_target, gate_mask


def sanvito_component_error_stats_from_e3nn(pred, target, mask, atomic_numbers):
    pred_sanvito = e3nn_to_sanvito_with_basis_padded(pred, atomic_numbers)
    target_sanvito = e3nn_to_sanvito_with_basis_padded(target, atomic_numbers)
    return masked_error_stats(pred_sanvito, target_sanvito, mask)


def single_channel_loss_and_metrics(model, batch, cfg, paw_stats=None, channel="total"):
    out = model(batch, output_order="e3nn")

    pred = out["paw_padded"]
    gate_logits = out["paw_gate_logits"]
    target = batch["target"]              # standardized (loss space) when paw_stats set
    # batch is a mace AtomicData (dict-like, no .get); target_phys is set in collate.
    target_phys = batch["target_phys"] if "target_phys" in batch else target
    mask = batch["mask"]

    if cfg.loss.name == "mse":
        value_loss = masked_mse_loss(pred, target, mask)
    elif cfg.loss.name == "mae":
        value_loss = masked_mae(pred, target, mask)
    elif cfg.loss.name == "huber":
        value_loss = masked_huber_loss(pred, target, mask, delta=cfg.loss.delta)
    else:
        raise ValueError(f"Unknown loss name: {cfg.loss.name}")

    # Gate-activity targets use the PHYSICAL target: zero-ness is a physical property,
    # and standardizing 0e copies shifts their zeros (see paw_stats.py / plan §0.7).
    gate_target, gate_mask = make_irrep_copy_activity_targets(
        target=target_phys,
        mask=mask,
        atomic_numbers=batch["atomic_numbers"],
        threshold=cfg.loss.gate_threshold,
        max_copies=gate_logits.shape[1],
    )

    gate_loss = masked_bce_with_logits(
        gate_logits,
        gate_target,
        gate_mask,
    )

    # Moment regularization and Sanvito-space reporting both use PHYSICAL
    # coefficients. De-standardize predictions before comparing to target_phys.
    pred_phys = (
        de_standardize(pred, batch["atomic_numbers"], channel, paw_stats)
        if paw_stats is not None else pred
    )

    moment_enabled = (
        channel == "total"
        and bool(getattr(cfg.loss, "moment_reg_enabled", False))
    )
    if moment_enabled:
        moment_loss, moment_stats = moment_regularization_loss(
            pred_phys,
            target_phys,
            batch["atomic_numbers"],
            lambda_tr1=float(getattr(cfg.loss, "moment_lambda_tr1", 0.05)),
            lambda_tr2=float(getattr(cfg.loss, "moment_lambda_tr2", 0.02)),
            eps=float(getattr(cfg.loss, "moment_eps", 1e-6)),
        )
    else:
        moment_loss = pred.new_tensor(0.0)
        moment_stats = {
            "moment_tr1_rel_mse": pred.new_tensor(0.0),
            "moment_tr2_rel_mse": pred.new_tensor(0.0),
        }

    loss = value_loss + cfg.loss.gate_weight * gate_loss + moment_loss

    # e3nn-space error is reported in the (standardized) loss space.
    e3nn_stats = masked_error_stats(pred, target, mask)

    # Sanvito-space error must be PHYSICAL (avoids a double conversion of the target).
    sanvito_stats = sanvito_component_error_stats_from_e3nn(
        pred_phys,
        target_phys,
        mask,
        batch["atomic_numbers"],
    )

    metrics = {
        "loss": loss,
        "loss_value": value_loss.detach(),
        "loss_gate": gate_loss.detach(),
        "loss_moment": moment_loss.detach(),
        "moment_tr1_rel_mse": moment_stats["moment_tr1_rel_mse"].detach(),
        "moment_tr2_rel_mse": moment_stats["moment_tr2_rel_mse"].detach(),
        "mae": e3nn_stats["mae"],
        "rmse": e3nn_stats["rmse"],
        "maxae": e3nn_stats["maxae"],
        "sanvito_mae": sanvito_stats["mae"],
        "sanvito_rmse": sanvito_stats["rmse"],
        "sanvito_maxae": sanvito_stats["maxae"],
        "rel_mae": relative_mae_by_atom(pred, target, mask),
    }

    return loss, metrics, out


# ----------------------------
# Lightning
# ----------------------------

class LightningPAWModule(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        cfg: SimpleNamespace,
        target_channel: str,
        out_dir: str | Path,
        paw_stats: "PAWStats | None" = None,
    ):
        super().__init__()

        self.model = model
        self.cfg = cfg
        self.target_channel = target_channel
        self.out_dir = Path(out_dir)
        self.paw_stats = paw_stats

        self.save_hyperparameters(
            {
                "config": namespace_to_dict(cfg),
                "target_channel": target_channel,
            },
            ignore=["model"],
        )

        self.test_acc = None
        self.test_per_structure = []
        self.test_csv_path = None
        self.test_speed_warmup_batches = int(
            getattr(cfg.lightning, "inference_speed_warmup_batches", 2)
        )

    def transfer_batch_to_device(self, batch, device, dataloader_idx=0):
        if hasattr(batch, "to"):
            return batch.to(device)

        out = {}
        for k, v in batch.items():
            out[k] = v.to(device) if torch.is_tensor(v) else v
        return out

    def forward(self, batch):
        return self.model(batch, output_order="e3nn")

    def configure_optimizers(self):
        return torch.optim.AdamW(
            [
                {
                    "params": self.model.backbone.parameters(),
                    "lr": self.cfg.optimizer.lr * self.cfg.optimizer.backbone_lr_multiplier,
                },
                {
                    "params": self.model.paw_head.parameters(),
                    "lr": self.cfg.optimizer.lr,
                },
            ],
            weight_decay=self.cfg.optimizer.weight_decay,
        )

    def _shared_step(self, batch, stage: str):
        loss, metrics, _ = single_channel_loss_and_metrics(
            model=self.model,
            batch=batch,
            cfg=self.cfg,
            paw_stats=self.paw_stats,
            channel=self.target_channel,
        )

        log_data = {
            f"{stage}/loss": metrics["loss"],
            f"{stage}/loss_value": metrics["loss_value"],
            f"{stage}/loss_gate": metrics["loss_gate"],
            f"{stage}/loss_moment": metrics["loss_moment"],
            f"{stage}/moment_tr1_rel_mse": metrics["moment_tr1_rel_mse"],
            f"{stage}/moment_tr2_rel_mse": metrics["moment_tr2_rel_mse"],

            f"{stage}/{self.target_channel}_mae": metrics["mae"],
            f"{stage}/{self.target_channel}_rmse": metrics["rmse"],
            f"{stage}/{self.target_channel}_maxae": metrics["maxae"],
            f"{stage}/{self.target_channel}_rel_mae": metrics["rel_mae"],

            f"{stage}/sanvito_{self.target_channel}_mae": metrics["sanvito_mae"],
            f"{stage}/sanvito_{self.target_channel}_rmse": metrics["sanvito_rmse"],
            f"{stage}/sanvito_{self.target_channel}_maxae": metrics["sanvito_maxae"],
        }

        self.log_dict(
            log_data,
            on_step=(stage == "train"),
            on_epoch=True,
            prog_bar=(stage != "train"),
            logger=True,
            batch_size=1,
            sync_dist=False,
        )

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def on_test_epoch_start(self):
        self.test_per_structure = []
        self.test_acc = {
            "n_batches": 0,
            "n_structures": 0,
            "n_atoms": 0,
            "n_coeff": 0,

            "sum_loss": 0.0,
            "sum_value_loss": 0.0,
            "sum_gate_loss": 0.0,
            "sum_moment_loss": 0.0,

            "sum_abs_err": 0.0,
            "sum_sq_err": 0.0,
            "max_abs_err": 0.0,

            "sum_sanvito_abs_err": 0.0,
            "sum_sanvito_sq_err": 0.0,
            "max_sanvito_abs_err": 0.0,

            "inference_time_s": 0.0,
            "timed_batches": 0,
        }

    def _sync_if_cuda(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def test_step(self, batch, batch_idx):
        self.model.eval()

        self._sync_if_cuda()
        t0 = time.perf_counter()
        out = self.model(batch, output_order="e3nn")
        self._sync_if_cuda()
        t1 = time.perf_counter()

        pred = out["paw_padded"]
        target = batch["target"]
        mask = batch["mask"]

        loss, metrics, _ = single_channel_loss_and_metrics(
            model=self.model,
            batch=batch,
            cfg=self.cfg,
            paw_stats=self.paw_stats,
            channel=self.target_channel,
        )

        # Report PHYSICAL test errors: de-standardize the prediction and compare
        # against the physical target in both e3nn and Sanvito space.
        if self.paw_stats is not None:
            pred_phys = de_standardize(pred, batch["atomic_numbers"], self.target_channel, self.paw_stats)
            target_phys = batch["target_phys"] if "target_phys" in batch else target
        else:
            pred_phys, target_phys = pred, target

        pred_sanvito = e3nn_to_sanvito_with_basis_padded(
            pred_phys,
            batch["atomic_numbers"],
        )
        target_sanvito = e3nn_to_sanvito_with_basis_padded(
            target_phys,
            batch["atomic_numbers"],
        )

        err = (pred_phys - target_phys)[mask]
        sanvito_err = (pred_sanvito - target_sanvito)[mask]

        n_coeff = int(err.numel())
        n_atoms = int(batch["atomic_numbers"].shape[0])
        n_structures = len(batch["paths"]) if "paths" in batch else 1

        if n_coeff > 0:
            abs_err = err.abs()
            sanvito_abs_err = sanvito_err.abs()

            self.test_acc["sum_abs_err"] += float(abs_err.sum().detach().cpu())
            self.test_acc["sum_sq_err"] += float((err ** 2).sum().detach().cpu())
            self.test_acc["max_abs_err"] = max(
                self.test_acc["max_abs_err"],
                float(abs_err.max().detach().cpu()),
            )

            self.test_acc["sum_sanvito_abs_err"] += float(sanvito_abs_err.sum().detach().cpu())
            self.test_acc["sum_sanvito_sq_err"] += float((sanvito_err ** 2).sum().detach().cpu())
            self.test_acc["max_sanvito_abs_err"] = max(
                self.test_acc["max_sanvito_abs_err"],
                float(sanvito_abs_err.max().detach().cpu()),
            )

            self.test_acc["n_coeff"] += n_coeff

        # ---- per-structure / per-atom error row (physical e3nn space) ----
        # MAE/MSE per atom = mean over that atom's valid (masked) coefficients.
        maskf = mask.float()
        diff = pred_phys - target_phys
        per_atom_count = maskf.sum(dim=1).clamp_min(1.0)
        atomic_mae = (diff.abs() * maskf).sum(dim=1) / per_atom_count
        atomic_mse = (diff ** 2 * maskf).sum(dim=1) / per_atom_count

        total_count = maskf.sum().clamp_min(1.0)
        total_mae = (diff.abs() * maskf).sum() / total_count
        total_mse = (diff ** 2 * maskf).sum() / total_count

        # Tr(D) and Tr(D^2) per-atom relative squared error, same definition as
        # the moment regularizer (rel = (pred - target) / (|target| + eps)). Every
        # atom maps to a PAW schema, so moments are defined for all rows.
        pred_m, _ = moments_from_coeffs(pred_phys, batch["atomic_numbers"], [1, 2])
        target_m, _ = moments_from_coeffs(target_phys, batch["atomic_numbers"], [1, 2])
        rel_sq = ((pred_m - target_m) / (target_m.abs() + 1e-6)) ** 2  # [n_atoms, 2]

        def _round_list(t):
            return [round(float(v), 8) for v in t.detach().cpu().tolist()]

        self.test_per_structure.append({
            "material_id": batch["material_ids"][0],
            "n_atoms": n_atoms,
            "n_coeff": n_coeff,
            "atomic_numbers": batch["atomic_numbers"].detach().cpu().tolist(),
            "total_mae": round(float(total_mae), 8),
            "atomic_mae": _round_list(atomic_mae),
            "total_mse": round(float(total_mse), 8),
            "atomic_mse": _round_list(atomic_mse),
            "total_tr1_rel_mse": round(float(rel_sq[:, 0].mean()), 8),
            "atomic_tr1_rel_mse": _round_list(rel_sq[:, 0]),
            "total_tr2_rel_mse": round(float(rel_sq[:, 1].mean()), 8),
            "atomic_tr2_rel_mse": _round_list(rel_sq[:, 1]),
        })

        if batch_idx >= self.test_speed_warmup_batches:
            self.test_acc["inference_time_s"] += float(t1 - t0)
            self.test_acc["timed_batches"] += 1

        self.test_acc["n_batches"] += 1
        self.test_acc["n_structures"] += n_structures
        self.test_acc["n_atoms"] += n_atoms
        self.test_acc["sum_loss"] += float(metrics["loss"].detach().cpu())
        self.test_acc["sum_value_loss"] += float(metrics["loss_value"].detach().cpu())
        self.test_acc["sum_gate_loss"] += float(metrics["loss_gate"].detach().cpu())
        self.test_acc["sum_moment_loss"] += float(metrics["loss_moment"].detach().cpu())

    def on_test_epoch_end(self):
        acc = self.test_acc
        eps = 1e-12

        n_batches = max(acc["n_batches"], 1)
        n_coeff = max(acc["n_coeff"], 1)
        inference_time_s = max(acc["inference_time_s"], eps)

        summary = {
            "target_channel": self.target_channel,

            "test_n_batches": acc["n_batches"],
            "test_n_structures": acc["n_structures"],
            "test_n_atoms": acc["n_atoms"],
            "test_n_coeff": acc["n_coeff"],

            "test_loss": acc["sum_loss"] / n_batches,
            "test_loss_value": acc["sum_value_loss"] / n_batches,
            "test_loss_gate": acc["sum_gate_loss"] / n_batches,
            "test_loss_moment": acc["sum_moment_loss"] / n_batches,

            "test_component_mae": acc["sum_abs_err"] / n_coeff,
            "test_component_rmse": math.sqrt(acc["sum_sq_err"] / n_coeff),
            "test_component_maxae": acc["max_abs_err"],

            "test_sanvito_component_mae": acc["sum_sanvito_abs_err"] / n_coeff,
            "test_sanvito_component_rmse": math.sqrt(acc["sum_sanvito_sq_err"] / n_coeff),
            "test_sanvito_component_maxae": acc["max_sanvito_abs_err"],

            "test_inference_time_s": acc["inference_time_s"],
            "test_timed_batches": acc["timed_batches"],
            "test_structures_per_second": acc["n_structures"] / inference_time_s,
            "test_atoms_per_second": acc["n_atoms"] / inference_time_s,
            "test_ms_per_structure": 1000.0 * inference_time_s / max(acc["n_structures"], 1),
            "test_ms_per_atom": 1000.0 * inference_time_s / max(acc["n_atoms"], 1),
        }

        self.log_dict(
            {f"test/{k}": v for k, v in summary.items() if isinstance(v, (int, float))},
            logger=True,
            prog_bar=False,
            sync_dist=False,
        )

        if self.trainer.is_global_zero:
            self.out_dir.mkdir(parents=True, exist_ok=True)

            with open(self.out_dir / "test_metrics_summary.json", "w") as f:
                json.dump(summary, f, indent=2)

            with open(self.out_dir / "test_metrics_summary.txt", "w") as f:
                for k, v in summary.items():
                    f.write(f"{k}: {v}\n")

            print(f"Wrote test summary to {self.out_dir}")

            csv_path = self.out_dir / "test_per_structure_errors.csv"
            fieldnames = [
                "material_id", "n_atoms", "n_coeff", "atomic_numbers",
                "total_mae", "atomic_mae",
                "total_mse", "atomic_mse",
                "total_tr1_rel_mse", "atomic_tr1_rel_mse",
                "total_tr2_rel_mse", "atomic_tr2_rel_mse",
            ]
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in self.test_per_structure:
                    # List-valued columns are serialized as JSON so they round-trip.
                    writer.writerow({
                        k: json.dumps(v) if isinstance(v, list) else v
                        for k, v in row.items()
                    })

            self.test_csv_path = str(csv_path)
            print(f"Wrote per-structure error CSV to {csv_path}")


# ----------------------------
# Export
# ----------------------------

@torch.no_grad()
def export_test_augmentation_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: str | Path,
    target_channel: str,
    paw_stats: "PAWStats | None" = None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    n_written = 0

    for batch in loader:
        batch = batch.to(device) if hasattr(batch, "to") else batch

        out = model(batch, output_order="e3nn")
        # De-standardize before writing physical coefficients to CHGCAR.
        pred_e3nn = out["paw_padded"]
        if paw_stats is not None:
            pred_e3nn = de_standardize(pred_e3nn, batch["atomic_numbers"], target_channel, paw_stats)
        pred_sanvito = e3nn_to_sanvito_with_basis_padded(
            pred_e3nn,
            batch["atomic_numbers"],
        )

        material_id = batch["material_ids"][0]
        atomic_numbers = batch["atomic_numbers"].detach().cpu()
        y = pred_sanvito.detach().cpu()
        mask = batch["mask"].detach().cpu()

        npz_path = out_dir / f"{material_id}_{target_channel}_aug.npz"
        txt_path = out_dir / f"{material_id}_{target_channel}_aug.txt"

        np.savez_compressed(
            npz_path,
            material_id=material_id,
            source_path=batch["paths"][0],
            channel=target_channel,
            atomic_numbers=atomic_numbers.numpy(),
            aug_sanvito_padded=y.numpy(),
            mask=mask.numpy(),
        )

        txt = predicted_aug_blocks_text(
            y_total_sanvito=y,
            atomic_numbers=atomic_numbers,
            y_mag_sanvito=None,
        )
        txt_path.write_text(txt)

        n_written += 1

    print(f"Wrote {n_written} test augmentation files to {out_dir}")


# ----------------------------
# Trainer setup
# ----------------------------

def make_lightning_logger(cfg: SimpleNamespace, out_dir: Path):
    if not getattr(cfg.wandb, "enabled", False):
        return False

    return WandbLogger(
        project=cfg.wandb.project,
        entity=getattr(cfg.wandb, "entity", None),
        name=cfg.wandb.name,
        save_dir=str(out_dir),
        tags=getattr(cfg.wandb, "tags", None),
        log_model=False,
        config=flatten_dict(namespace_to_dict(cfg)),
    )


def make_lightning_trainer(cfg: SimpleNamespace, out_dir: Path):
    callbacks = [
        ModelSummary(max_depth=int(getattr(cfg.lightning, "model_summary_depth", 2))),
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=str(out_dir),
            filename="best",
            monitor="val/loss",
            mode="min",
            save_top_k=int(getattr(cfg.lightning, "save_top_k", 1)),
            save_last=True,
        ),
    ]

    return pl.Trainer(
        accelerator=getattr(cfg.lightning, "accelerator", "auto"),
        devices=getattr(cfg.lightning, "devices", "auto"),
        precision=getattr(cfg.lightning, "precision", 32),
        max_epochs=int(cfg.epochs),
        logger=make_lightning_logger(cfg, out_dir),
        callbacks=callbacks,
        log_every_n_steps=int(getattr(cfg.lightning, "log_every_n_steps", 1)),
        default_root_dir=str(out_dir),
        enable_checkpointing=True,
        enable_model_summary=True,
    )


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    # Per-split overrides: one shared config, one submit script per split (see runs/).
    parser.add_argument("--split-name", type=str, default=None,
                        help="Override project.split_name (wandb/project naming).")
    parser.add_argument("--split-file", type=str, default=None,
                        help="Override data.split_file (datasplits_*.json).")
    parser.add_argument("--stats-file", type=str, default=None,
                        help="Override data.stats_file: load precomputed PAW stats "
                             "instead of recomputing from the train split.")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Override the effective output dir (keeps per-split runs "
                             "from colliding, since run_name does not encode the split).")
    args = parser.parse_args()

    if pl is None:
        raise ImportError("Install Lightning with: pip install lightning")

    cfg = load_config(args.config)
    # Apply split_name before apply_auto_names (it feeds the project/wandb names).
    if args.split_name is not None:
        cfg.project.split_name = args.split_name
    if args.split_file is not None:
        cfg.data.split_file = args.split_file
    if args.stats_file is not None:
        cfg.data.stats_file = args.stats_file
    cfg = apply_runtime_paths(cfg)
    if args.out_dir is not None:
        cfg.project.effective_out_dir = args.out_dir
    cfg = apply_auto_names(cfg)

    seed_everything(cfg.seed)
    pl.seed_everything(cfg.seed, workers=True)

    target_channel = cfg.data.augmentation_channel
    if target_channel not in {"total", "mag"}:
        raise ValueError(f"augmentation_channel must be total or mag, got {target_channel}")

    out_dir = Path(cfg.project.effective_out_dir) / cfg.project.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "config_used.yaml", "w") as f:
        yaml.safe_dump(namespace_to_dict(cfg), f, sort_keys=False)

    print(f"Project:        {cfg.project.name}")
    print(f"Run name:       {cfg.project.run_name}")
    print(f"Target channel: {target_channel}")
    print(f"HPC paths:      {cfg.runtime.is_hpc}")
    print(f"Data dir:       {cfg.project.effective_data_dir}")
    print(f"Out dir:        {out_dir}")

    train_files, val_files, test_files, using_json_split, split_missing = get_train_val_test_files(cfg)

    if using_json_split and any(len(v) > 0 for v in split_missing.values()):
        missing_path = out_dir / "missing_split_ids.json"
        with open(missing_path, "w") as f:
            json.dump(split_missing, f, indent=2)
        print(f"Wrote missing split ID log to {missing_path}")

    # Per-element target standardization stats, computed on the TRAIN split only,
    # saved alongside the checkpoint so inference is reproducible (see paw_stats.py).
    stats_min_atoms = int(getattr(cfg.data, "stats_min_atoms", 50))

    # A precomputed stats file (config data.stats_file or --stats-file) skips the
    # per-run recompute. "auto"/empty means "recompute from this run's train split".
    stats_file = getattr(cfg.data, "stats_file", None)
    use_stats_file = (
        stats_file is not None
        and str(stats_file).strip().lower() not in {"", "none", "null", "auto"}
    )
    if use_stats_file:
        if not Path(stats_file).exists():
            raise FileNotFoundError(f"stats_file not found: {stats_file}")
        paw_stats = PAWStats.load(str(stats_file))
        print(f"Loaded precomputed PAW standardization stats from {stats_file}")

    if using_json_split:
        if not use_stats_file:
            paw_stats = compute_paw_stats([str(f) for f in train_files], min_atoms=stats_min_atoms)
        train_set = PAWCHGCARDataset(train_files, target_channel=target_channel, stats=paw_stats)
        val_set = PAWCHGCARDataset(val_files, target_channel=target_channel, stats=paw_stats)
        test_set = PAWCHGCARDataset(test_files, target_channel=target_channel, stats=paw_stats)
    else:
        dataset = PAWCHGCARDataset(train_files, target_channel=target_channel)
        train_idx, val_idx = make_element_covered_split(dataset, cfg.val_fraction, cfg.seed)
        if not use_stats_file:
            # Train-only provenance: compute stats over the train subset's files, attach.
            train_subset_files = [dataset.files[i] for i in train_idx]
            paw_stats = compute_paw_stats([str(f) for f in train_subset_files], min_atoms=stats_min_atoms)
        dataset.stats = paw_stats
        train_set = torch.utils.data.Subset(dataset, train_idx)
        val_set = torch.utils.data.Subset(dataset, val_idx)
        test_set = None

    paw_stats.save(out_dir / "paw_stats.pt")
    print(f"Saved PAW standardization stats to {out_dir / 'paw_stats.pt'}")

    # Use all known PAW elements to avoid expensive CHGCAR scanning for z_table.
    atomic_numbers = sorted(Z_TO_SCHEMA.keys())

    hidden_irreps = hidden_irreps_from_width(
        cfg.model.hidden_width,
        cfg.model.max_ell,
    )

    print(f"Hidden irreps: {hidden_irreps}")

    cueq_config = build_cueq_config(cfg)
    if cueq_config is not None:
        print(f"cuequivariance enabled (layout={cueq_config.layout_str})")

    model = PAWAugModel(
        hidden_irreps=hidden_irreps,
        atomic_numbers=atomic_numbers,
        target_channel=target_channel,
        r_max=cfg.model.r_max,
        max_ell=cfg.model.max_ell,
        num_interactions=cfg.model.num_interactions,
        correlation=cfg.model.correlation,
        avg_num_neighbors=cfg.model.avg_num_neighbors,
        use_tensor_product_for_high_L=cfg.model.use_tensor_product_for_high_L,
        cueq_config=cueq_config,
    )

    def make_loader(ds, shuffle: bool):
        return DataLoader(
            ds,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            collate_fn=lambda items: collate_mace_graphs(
                items,
                z_table=model.backbone.z_table,
                r_max=model.backbone.r_max,
            ),
            num_workers=int(getattr(cfg, "num_workers", 0)),
        )

    train_loader = make_loader(train_set, shuffle=True)
    val_loader = make_loader(val_set, shuffle=False)
    test_loader = make_loader(test_set, shuffle=False) if test_set is not None else None

    lit_model = LightningPAWModule(
        model=model,
        cfg=cfg,
        target_channel=target_channel,
        out_dir=out_dir,
        paw_stats=paw_stats,
    )

    trainer = make_lightning_trainer(cfg, out_dir)

    trainer.fit(
        lit_model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )

    if test_loader is not None:
        best_ckpt = trainer.checkpoint_callback.best_model_path
        ckpt_path = best_ckpt if best_ckpt else None

        trainer.test(
            lit_model,
            dataloaders=test_loader,
            ckpt_path=ckpt_path,
        )

        if bool(getattr(cfg.data, "export_test_predictions", False)):
            if ckpt_path:
                ckpt = torch.load(ckpt_path, map_location=lit_model.device)
                lit_model.load_state_dict(ckpt["state_dict"])

            if getattr(cfg.data, "aug_pred_dir_test", "auto") == "auto":
                aug_pred_dir_test = out_dir / f"aug_pred_dir_test_{target_channel}"
            else:
                aug_pred_dir_test = Path(cfg.data.aug_pred_dir_test)

            export_test_augmentation_predictions(
                model=lit_model.model,
                loader=test_loader,
                device=lit_model.device,
                out_dir=aug_pred_dir_test,
                target_channel=target_channel,
                paw_stats=lit_model.paw_stats,
            )

    print("Done")

    if getattr(lit_model, "test_csv_path", None):
        print(f"Per-structure test error CSV: {lit_model.test_csv_path}")


if __name__ == "__main__":
    main()
