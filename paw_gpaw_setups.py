# gpaw_setups.py
from __future__ import annotations

import os
# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 defaults
# weights_only=True and rejects them. Match the vendored mace/paw convention so
# this module imports standalone. Set before e3nn (pulled in via paw_mace_model).
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from ase.data import atomic_numbers as ASE_Z, chemical_symbols

from paw_mace_model import SCHEMA_L_CHANNELS


"""
GPAW PAW-setup registry for the density-matrix ML target.

Why this file exists
--------------------
GPAW stores the on-site density matrix `D_asp[a]` in the setup's own
partial-wave index order: `i = (j, m)`, outer loop over radial channels `j`
(in `setup.l_j` order), inner loop over `m = -l .. +l`. For the ML target we
recouple each `(l1, l2)` block into O(3) irreps, which requires knowing the
per-element list of channel angular momenta `l_j` AND their order.

`l_j` is a property of the specific PAW dataset file (e.g. `Cl.PBE.gz`), not of
the element alone, so it must be read from the actual setups used to generate
the data. That introspection (`introspect_setups`) needs a full GPAW install
with its dataset files, so it runs on the cluster / wherever the DFT ran, and
caches the result to `gpaw_setups.json`. Training then only reads the json.

GPAW orders channels per-setup and NOT l-grouped -- the orderings are wildly
element-specific (Li `[0, 1, 0]`, Cu `[0, 1, 2, 0, 1, 2]`, Re `[0, 1, 1, 2, 0, 2]`,
La `[0, 0, 1, 1, 2, 3, 2, 3]`), whereas the model's `SCHEMA_L_CHANNELS` are
l-grouped (`[0, 0, 1, 1, 2]`). We therefore also expose the index permutation
that maps GPAW-native `(l, m)` order to the model's l-grouped order, so the
existing schema / reconstruct / stats machinery can be reused verbatim on the
permuted matrix.

The registry is always built from introspection (never a hardcoded guess): run
`python paw_gpaw_setups.py introspect` once to write `gpaw_setups.json`, which
training then reads without needing GPAW. Every element that appears in real
GPAW data necessarily has an installed setup (else the data couldn't exist), so
introspection always covers exactly what's needed.
"""


REGISTRY_JSON = Path(__file__).with_name("gpaw_setups.json")


# ni (partial-wave count) -> schema key, derived from SCHEMA_L_CHANNELS.
_NI_TO_SCHEMA: Dict[int, int] = {
    sum(2 * l + 1 for l in ls): schema for schema, ls in SCHEMA_L_CHANNELS.items()
}


def canonical_grouping(l_j: List[int]) -> Tuple[List[int], List[int]]:
    """
    Map GPAW-native channel order to the model's l-grouped order.

    Returns:
      grouped_l_channels: l_j sorted ascending by l (stable) -> matches
                          SCHEMA_L_CHANNELS[schema].
      perm:               length-ni index list s.t. for a native matrix D,
                          D_grouped = D[perm][:, perm] is in grouped (l, m) order.
                          perm[grouped_position] = native_index.
    """
    # Native (l, m) index block per radial channel j.
    native_blocks: List[List[int]] = []
    idx = 0
    for l in l_j:
        n = 2 * l + 1
        native_blocks.append(list(range(idx, idx + n)))
        idx += n

    order = sorted(range(len(l_j)), key=lambda j: l_j[j])  # stable -> l-major
    grouped_l_channels = [l_j[j] for j in order]

    perm: List[int] = []
    for j in order:
        perm.extend(native_blocks[j])

    return grouped_l_channels, perm


def schema_for_l_channels(grouped_l_channels: List[int]) -> int:
    """Match a grouped l-channel list to an existing schema, or raise."""
    for schema, ls in SCHEMA_L_CHANNELS.items():
        if list(ls) == list(grouped_l_channels):
            return schema
    ni = sum(2 * l + 1 for l in grouped_l_channels)
    raise KeyError(
        f"GPAW l-channels {grouped_l_channels} (ni={ni}) has no matching schema in "
        f"SCHEMA_L_CHANNELS. A new schema/irreps entry is needed for this setup."
    )


class GPAWSetupRegistry:
    """Per-element GPAW setup metadata needed to build the ML target."""

    def __init__(self, setups: Dict[str, List[int]]):
        # setups: symbol -> native l_j
        self._l_j: Dict[int, List[int]] = {}
        self._grouped: Dict[int, List[int]] = {}
        self._perm: Dict[int, torch.Tensor] = {}
        self._schema: Dict[int, int] = {}

        for symbol, l_j in setups.items():
            Z = int(ASE_Z[symbol])
            grouped, perm = canonical_grouping(list(l_j))
            schema = schema_for_l_channels(grouped)
            self._l_j[Z] = list(l_j)
            self._grouped[Z] = grouped
            self._perm[Z] = torch.tensor(perm, dtype=torch.long)
            self._schema[Z] = schema

    def __contains__(self, Z: int) -> bool:
        return int(Z) in self._schema

    def elements(self) -> List[int]:
        return sorted(self._schema)

    def l_j(self, Z: int) -> List[int]:
        return self._l_j[int(Z)]

    def schema(self, Z: int) -> int:
        return self._schema[int(Z)]

    def perm(self, Z: int) -> torch.Tensor:
        """LongTensor `perm` s.t. D_grouped = D_native[perm][:, perm]."""
        return self._perm[int(Z)]

    def ni(self, Z: int) -> int:
        return int(self._perm[int(Z)].numel())

    def require(self, atomic_numbers) -> None:
        """Raise a clear error listing any elements missing from the registry."""
        missing = sorted(
            {int(z) for z in atomic_numbers} - set(self._schema)
        )
        if missing:
            syms = [chemical_symbols[z] for z in missing]
            raise KeyError(
                f"No GPAW setup metadata for elements {syms} (Z={missing}). "
                f"Re-run `python paw_gpaw_setups.py introspect --data-dir data/GPAW` "
                f"to (re)generate {REGISTRY_JSON.name}."
            )


def load_registry(path: Path | str | None = None) -> GPAWSetupRegistry:
    """Load the setup registry from the introspected `gpaw_setups.json`."""
    path = Path(path) if path is not None else REGISTRY_JSON
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate it with "
            f"`python paw_gpaw_setups.py introspect --data-dir data/GPAW` "
            f"(needs GPAW importable, which it is in this .venv)."
        )
    raw = json.loads(path.read_text())
    setups = {sym: entry["l_j"] for sym, entry in raw["setups"].items()}
    return GPAWSetupRegistry(setups)


# ----------------------------
# Introspection (cluster only: needs a full GPAW install + dataset files)
# ----------------------------

def introspect_setups(
    symbols: List[str],
    xc: str = "PBE",
    setups: Dict[str, str] | None = None,
) -> Dict[str, dict]:
    """
    Read native (n_j, l_j, id_j) for each element from its GPAW PAW dataset.

    Requires `gpaw` importable AND its dataset files on GPAW_SETUP_PATH. Uses the
    same setup selection GPAW uses at runtime, so pass `setups={'Fe': 'Fe.PBE'}`
    etc. if the DFT run used non-default setups.
    """
    from gpaw.setup_data import SetupData

    setups = setups or {}
    out: Dict[str, dict] = {}
    for symbol in symbols:
        name = setups.get(symbol)  # None -> default variant
        data = SetupData(symbol, xc, name=name) if name else SetupData(symbol, xc)
        l_j = [int(l) for l in data.l_j]
        n_j = [int(n) for n in data.n_j]
        ni = sum(2 * l + 1 for l in l_j)
        # Sanity: the grouped channels must map to a known schema.
        grouped, _ = canonical_grouping(l_j)
        schema = schema_for_l_channels(grouped)
        out[symbol] = {
            "n_j": n_j,
            "l_j": l_j,
            "id_j": [str(x) for x in getattr(data, "id_j", [])],
            "ni": ni,
            "schema": schema,
        }
    return out


def discover_symbols(data_dir: Path | str) -> List[str]:
    """Unique chemical species across all struc.xyz files under data_dir."""
    from ase.io import read

    data_dir = Path(data_dir)
    symbols: set[str] = set()
    for xyz in sorted(data_dir.rglob("struc.xyz")):
        atoms = read(xyz)
        symbols.update(atoms.get_chemical_symbols())
    return sorted(symbols)


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="GPAW setup introspection / caching")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("introspect", help="read setups via GPAW and cache to json")
    p.add_argument("--symbols", nargs="*", default=None,
                   help="element symbols; if omitted, discovered from --data-dir")
    p.add_argument("--data-dir", default="data/GPAW")
    p.add_argument("--xc", default="PBE")
    p.add_argument("--out", default=str(REGISTRY_JSON))

    sub.add_parser("show", help="print the currently loadable registry")

    args = ap.parse_args()

    if args.cmd == "introspect":
        symbols = args.symbols or discover_symbols(args.data_dir)
        print(f"Introspecting {len(symbols)} elements: {symbols}")
        setups = introspect_setups(symbols, xc=args.xc)
        Path(args.out).write_text(json.dumps({"xc": args.xc, "setups": setups}, indent=2))
        for sym, e in setups.items():
            print(f"  {sym:3s} l_j={e['l_j']} ni={e['ni']} -> schema {e['schema']}")
        print(f"Wrote {args.out}")

    elif args.cmd == "show":
        reg = load_registry()
        for Z in reg.elements():
            print(f"  {chemical_symbols[Z]:3s} (Z={Z}) l_j={reg.l_j(Z)} "
                  f"ni={reg.ni(Z)} -> schema {reg.schema(Z)}")


if __name__ == "__main__":
    _main()
