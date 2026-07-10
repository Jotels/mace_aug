# PAW-MACE Readout — Tensor Products, ℓ_max, and High-L

Analysis of the `PAWTensorProductHead` readout and how the backbone's `max_ell`
controls which output L are reachable. Companion to `paw_mace_review.md`
(findings) and `paw_mace_model_summary.md` (what the code does).

---

## TL;DR / decisions taken

- **Set `max_ell: 2 → 3`** in `config.yaml` + `local_config.yaml`. Config flip
  only; MACE supports ℓ=3 natively (no model surgery).
- **Readout stays degree-2, `FullTensorProduct → TensorSquare`** in
  `paw_mace_model.py` (`PAWTensorProductHead`). No cubic head.

Both changes verified: schema-390 now produces nonzero output for all L=0–6, and
the dual head fills `[15,33,78,138,390]`.

---

## Why: the ℓ-budget controls reachable output L

`o3.Linear` cannot manufacture an irrep its input lacks (verified: ℓ≤3 → `4e`
gives 0 params, 0 output). So:

- **Seed ℓ_max is capped by hidden (node_feats) ℓ_max.** The head's default
  `seed_irreps = "…+16x3o"` (ℓ=3) only works if node_feats carry ℓ=3.
- **A degree-2 tensor square of ℓ≤L_seed reaches output L ≤ 2·L_seed.**

Node features here: `hidden_irreps_from_width(width, max_ell)` builds
`width×{0e,1o,2e,…}` up to `max_ell`; `node_feats = (hidden × num_interactions)`
(multiplicity scaled, ℓ_max unchanged). So **node_feats ℓ_max = max_ell**.

### The bug that was there (max_ell=2)

- `16x3o` seed block was **identically zero** (dead params; inflated the
  FullTensorProduct with all-zero `3o⊗…` paths).
- Effective readout = degree-2 over ℓ≤2 → reaches **only L ≤ 4**.
- Schema 390 needs L ≤ 6 ⇒ **`5o` (4 coeffs) and `6e` (3 coeffs) were
  structurally zero — unpredictable regardless of weights.** `3o`/`4e` survived
  but single-path thin (`3o`←`1o⊗2e`, `4e`←`2e⊗2e`).

With `max_ell=3` the `3o` seed is alive and `3⊗3` reaches L=6 → all schema-390 L
representable.

---

## Path diversity (the real "thinness" metric)

Copy-count redundancy is huge everywhere (≥45×), so linear-mix capacity is never
the bottleneck. What matters is **# distinct source (ℓ1,ℓ2) pairs** feeding each
output L. For seed ℓ_max=3, TensorSquare:

| out L | source-pairs | out L | source-pairs |
|---|---|---|---|
| 0e | 4 | 4e | 4 |
| 1o | 6 | 5o | **2** |
| 2e | 7 | 6e | **1** (f² only) |
| 3o | 6 | | |

So `6e` is a pure quadratic form in the ℓ=3 seed alone. Enriching it further would
need **ℓ=4 in the seed** — which needs backbone ℓ=4 (off the table), *not* bigger
multiplicities. An ℓ=4 seed would lift `6e` 1→4, `5o` 2→6 source-pairs at +44%
readout cost — **not pursued** (see data below).

To reach L=5,6 from ℓ≤2 *without* raising backbone ℓ_max you'd need a **degree-3
(cubic)** coupling ((ℓ≤2)³ → L=0..6, verified). Also not pursued.

---

## Why degree-2 is enough: the data

Per-L RMS of actual `total` targets (e3nn order, 5 CHGCARs in `data/`):

| schema | n_atoms | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---|---|---|---|---|---|---|
| 33  | 76 | 6.0e-1 | 6.9e-2 | 3.1e-2 | — | — | — | — |
| 78  | 2 | 6.8e-1 | 2.8e-3 | 9.4e-4 | 0 | 0 | — | — |
| 138 | 13 | 8.1e-1 | 2.5e-1 | 1.7e-1 | **5.6e-2** | **7.9e-2** | — | — |
| 390 | 2 (La) | 5.7e-1 | ~0 | 4.6e-3 | 0 | 0 | 0 | 0 |

- **Schema-390 high-L is empirically ~0** on the (tiny) f-sample → the previously
  structural-zero `5o`/`6e` lost no signal. Kills the case for a cubic head.
- **The real high-L content is in schema 138** (well-sampled TMs): L3≈0.056,
  L4≈0.079 (~10% of L0). This is where `max_ell=3` helps most — it gives `3o`/`4e`
  more coupling paths and direct ℓ=3 content.

---

## Physics note: symmetric matrix ↔ TensorSquare

Target `D_ij = Σ_n f_n c_n⊗c_n` is a symmetric outer product. The model predicts
only the packed `i≤j` blocks (even-L-only on diagonals), so symmetry/hermiticity
is enforced *by target construction*, not the net. `TensorSquare` = Sym²(seed)
matches this exactly: the antisymmetric self-couplings FullTensorProduct wastes
are precisely the ones that vanish for a symmetric D. (Not enforced: PSD-ness.)

---

## Caveats / open items

- f-sample is **2 La atoms** — enough to say "don't build a cubic head," not to
  certify schema-390 high-L is always 0. A low-symmetry f-site (Ce/Nd/U) could
  populate `5o`/`6e`. Mark schema-390 high-L **representable but unvalidated**.
- Ties to `paw_mace_review.md` open item: L=5,6 Sanvito basis convention is
  untested *and* the data there is ~0, so the convention can't be validated from
  this data.
- Not done (optional hardening): assert `seed ℓ_max ≤ hidden ℓ_max` so a
  mismatched seed can't silently create dead channels again.
- Still open from the review: `element_bias` L>0 equivariance blocker (see
  `paw_mace_action_plan.md`), `output_order="sanvito"` footgun.
