# PAW-MACE Model — Summary

What `paw_mace_model.py` + `paw_basis_transform.py` actually do: predict the
**per-atom PAW augmentation occupancies** (the $D^a_{ij}$ objects from
`paw_augmentation_occupancies.md`) as an equivariant readout on top of a MACE
backbone, and reconcile two different real-spherical-harmonic conventions.

---

## 1. What is being predicted

The target for each atom is the packed set of augmentation-occupancy
coefficients. Physically this is the on-site density matrix $D^a_{ij}$, but
stored in **angular-momentum-resolved form**:

- Enumerate the atom's partial-wave/projector channels, each with an angular
  momentum $\ell$ (`SCHEMA_L_CHANNELS`, e.g. schema 15 = `[0,0,1]` = channels
  $s,s,p$).
- Take symmetric channel pairs $(i \le j)$ — the packed $D_{ij}$.
- Each pair's angular product $\ell_1 \otimes \ell_2$ decomposes into coupled
  $L = |\ell_1-\ell_2|,\dots,\ell_1+\ell_2$ (step 2), each with $2L+1$
  components $M=-L..+L$. This is the Gaunt/spherical-tensor decomposition of the
  one-center density.

Flattening all `(pair, L, M)` gives a fixed-length vector per element — the
**schema**. Five schemas appear:

| schema (dim) | channels | e3nn irreps |
|---|---|---|
| 15  | `[0,0,1]`             | `4x0e + 2x1o + 1x2e` |
| 33  | `[0,0,1,1]`           | `6x0e + 4x1o + 3x2e` |
| 78  | `[0,0,1,1,2]`         | `7x0e + 6x1o + 6x2e + 2x3o + 1x4e` |
| 138 | `[0,0,1,1,2,2]`       | `9x0e + 8x1o + 10x2e + 4x3o + 3x4e` |
| 390 | `[0,0,1,1,2,2,3,3]`   | `12x0e + 12x1o + 17x2e + 12x3o + 10x4e + 4x5o + 3x6e` |

`Z_TO_SCHEMA` maps each element to its schema. Every irrep carries natural
parity $(-1)^L$ (provable: within any channel pair $L \equiv \ell_1+\ell_2
\pmod 2$), so `0e,1o,2e,3o,4e,5o,6e` — no parity ambiguity. An import-time
assert checks `Irreps(schema).dim == schema`.

Two physical channels are predicted (`DualChannelPAWHead`): **total**
($D^\uparrow + D^\downarrow$) and **magnetization** ($D^\uparrow - D^\downarrow$),
each a separate head. Both transform as scalar fields under rotation (collinear
spin assumption), hence identical irreps.

---

## 2. Two coordinate conventions: Sanvito/CHGCAR vs e3nn

The raw data (CHGCAR / "Sanvito" ordering) and e3nn differ in **two independent
ways**, handled separately:

1. **Ordering** — Sanvito is *pair-major → L-major → M*; e3nn groups *all copies
   of a given L together*. `build_sanvito_blocks` / `build_e3nn_slices` /
   `build_permutations` produce the index permutation between them.
2. **Basis (axis/phase convention)** — within a fixed $L$ block the two real-SH
   conventions are related by an orthogonal $Q_L \in O(2L+1)$.
   `basis_matrix_sanvito_to_e3nn` builds $Q_L$ by least-squares fitting Sanvito
   harmonics to e3nn harmonics on a Fibonacci sphere, then SVD-projecting to the
   nearest orthogonal matrix. Coefficient transform: $c_E = Q_L c_S$; inverse is
   $Q_L^\top$. A roundtrip test asserts $<10^{-10}$.

`sanvito_real_sh` gives explicit Cartesian real SH for $L\le4$ (matching
Sanvito's code); for $L=5,6$ (only in schema 390) it *assumes* the convention is
e3nn evaluated at permuted axes `[y,z,x]`.

The full data-space transform (permutation **and** basis rotation, padded/masked
across schemas) lives in `sanvito_to_e3nn_with_basis_padded` and its inverse.

---

## 3. Architecture

```
batch ── MACE backbone ──▶ node_feats h  [n_atoms, hidden_irreps.dim]
                                   │
                        DualChannelPAWHead
                     ┌─────────────┴─────────────┐
              total MultiSchemaPAWHead     mag MultiSchemaPAWHead
                     │  (per schema)
     ┌───────────────┼────────────────────────┐
  value head      gate head                element_bias
 (equivariant)  (n_copies × 0e)         (Embedding 119×390)
     │               │                        │
     └── y = sigmoid(gate) · (value + bias) ──┘   [e3nn order]
                     │
        optional permutation → "sanvito" order
```

**Value heads** (one per schema), two flavors:
- `PAWIrrepHead` — plain `o3.Linear(hidden → out)`. Requires hidden to already
  contain the needed $L$.
- `PAWTensorProductHead` (default) — projects to `seed_irreps`
  (`32x0e+32x1o+24x2e+16x3o`), forms `FullTensorProduct(seed, seed)`, then
  `o3.Linear` to the schema irreps. The tensor square reaches $L=6$ (from
  $3\otimes3$) even if hidden only goes to $\ell=3$. Used for all schemas when
  `use_tensor_product_for_high_L=True`.

**Zero-inflation gating** (`MultiSchemaPAWHead`): most occupancy coefficients are
~0. A `gate_head` (`o3.Linear(hidden → n_copies × 0e)`) emits one **scalar**
logit per irrep copy; `sigmoid(gate)` multiplies the whole copy. Scalar × irrep
is equivariance-safe. Output is `sigmoid(gate)·(value + element_bias)`.

**Routing / output**: atoms are grouped by schema; each group runs its head;
results are scattered into a padded `[n_atoms, 390]` tensor with a boolean
`mask`, plus a `ragged` dict and gate logits/mask. `output_order="e3nn"` returns
grouped order; `"sanvito"` applies **only the permutation** (not $Q_L$).

`PAWMACEModel` wraps a backbone, pulls `node_feats`, runs the dual head, and adds
back-compat aliases (`paw_aug_*` → total). `masked_mse` is the only loss helper.

---

## 4. Intended data flow

- **Training**: CHGCAR targets → `sanvito_to_e3nn_with_basis_padded` → e3nn
  basis; model predicts in e3nn basis; `masked_mse` on the masked coefficients.
- **Inference / writeback**: model (e3nn) → `e3nn_to_sanvito_with_basis_padded`
  → CHGCAR order+basis. (Note: the model's own `output_order="sanvito"` does
  *not* apply $Q_L$ and must not be used for writeback — see review notes.)

---

## 5. Relation to the physics notes

The learned target is the converged per-atom $D^a_{ij}$ of
`paw_augmentation_occupancies.md`, in its angular `(pair, L, M)` form. Its
dimensionality is ragged by element (the schema), exactly as anticipated. A
clean linear scalar such as the kinetic-energy correction
$\Delta T^a = \sum_{ij} D^a_{ij}\,\Delta K^a_{ij}$ is *not* currently a target —
the model predicts the full coefficient vector, from which such contractions
could be formed downstream.
