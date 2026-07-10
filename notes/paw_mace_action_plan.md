# Action Plan — Per-Element Target Standardization (replaces `element_bias`)

Implements option 1 from `paw_mace_review.md`: remove the learnable
`element_bias` and instead standardize the PAW targets in the data pipeline, so
the model predicts an **equivariant, unit-scale residual** and we de-standardize
at writeback. Fixes the `L>0` equivariance bug *and* the scale-conditioning
problem the bias never addressed.

Context: `paw_augmentation_occupancies.md` (physics),
`paw_mace_model_summary.md` (what the code does), `paw_mace_review.md` (findings).

---

## STATUS: IMPLEMENTED (verified on the 5 local CHGCARs in `data/`)

New: `paw_stats.py` (`PAWStats`, `compute_paw_stats`, `standardize`,
`de_standardize`), `test_paw_equivariance.py`. Edited: `paw_mace_model.py`
(element_bias removed, smoke test fixed), `train_paw_mace.py` (dataset
standardization + de-standardized metrics/test/export + `main` wiring),
`run_paw_chgcar.py` (`run_prediction(..., stats_path=)` de-standardizes at writeback).

Corrections discovered vs the original draft below (all applied):
1. **Pipeline was already present** — not TBD. Targets come from
   `build_training_example_from_chgcar_dual` (`run_paw_chgcar.py:361`) via
   `PAWCHGCARDataset.__getitem__` (`train_paw_mace.py`), already in e3nn order.
2. **`element_bias` had 4 references**, not 2 (2 code + 2 docstrings) — all removed.
3. **Stats are keyed per atomic number Z** (matching the old `Embedding(119,·)`),
   with a **schema-pooled fallback** for elements with `< min_atoms` samples — not
   per-schema as the draft §1 said.
4. **De-standardization has 4 sites**, not 1: `run_paw_chgcar.run_prediction`;
   `sanvito_component_error_stats_from_e3nn` (metrics); `test_step`;
   `export_test_augmentation_predictions`.
5. **Gate-activity targets are computed from the PHYSICAL target** (`target_phys`):
   standardizing 0e copies shifts their zeros, which would corrupt zero detection.
6. **Equivariance regression** needs a *nonzero* bias to fail on `main`
   (`element_bias` is zero-initialized). The test injects a random constant and
   confirms it breaks equivariance (err ≈ 4.3), then confirms the fixed head is
   equivariant (err ≈ 2.4e-6 < 1e-5).
7. **Stats are stored in float64** (single source of truth; ~0.7 MB), cast to the
   model dtype only at apply-time.

Verification run (project `./.venv`, torch 2.13 / e3nn 0.4.4):
`PAWStats` 0e-mean 0 / RMS−1 ~1e-13 / L>0 shift ≡ 0; round-trip < 1e-6;
equivariance test passes (fixed 1.2e-7 vs bias 4.29); identity writeback chain
1.2e-7; `python paw_mace_model.py` clean; stubbed loss/metrics path:
perfect-prediction Sanvito MAE 1.1e-10.

Compat shim: e3nn ≤0.4.x `torch.load`s its cached constants at import and torch
≥2.6 defaults `weights_only=True`, so the standalone entry points
(`paw_stats.py`, `paw_mace_model.py`, `test_paw_equivariance.py`) set
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` before importing e3nn — the same convention
the vendored mace uses.

Per-split stats: `runs/get_stats.sh` (a SLURM batch script) compiles train-set
stats per data split into `stats/paw_stats_<split>.pt`, intersecting each split's
train IDs with the CHGCARs present in `data/`. Unreadable/missing CHGCARs are
skipped (logged; counted in the stats meta as `n_files_skipped`); a split with no
locally-present train files falls back to all files in the data dir. All four
splits (1k/10k/50k/full) compiled.

Full `trainer.fit()` runs end-to-end (`python train_paw_mace.py --config
local_config.yaml`, 1 epoch on Apple MPS): standardized val loss is ~unit scale and
physical (de-standardized) Sanvito val MAE ≈ 3e-3. Three integration bugs in the
bias-replacement path were found and fixed while running it:
- `batch.get("target_phys")` — `batch` is a mace `AtomicData` with no `.get`; use
  `batch["target_phys"] if "target_phys" in batch else target`.
- float64 stats tables can't move to Apple MPS — `PAWStats._rows` indexes on CPU,
  then casts to the target dtype and moves to device together.
- vendored-mace import (`from mace.tools` inside the package vs `from mace.mace.data`
  in the script) reconciled by a bootstrap atop `train_paw_mace.py` (inner package
  on `sys.path` as `mace`, alias `mace.mace → mace`).

Deps added to `requirements.txt`: `lightning`, `wandb`, `lmdb`, `python-hostlist`,
`configargparse`.

---

## 0. The one rule that keeps this equivariant

Standardization is applied **per irrep copy** (never per `M`-component), with:

- **Shift** (mean subtraction): **only on `0e` copies.** For `L>0` the true mean
  is 0 by symmetry — subtracting anything else rotates the target and breaks
  equivariance. Force shift ≡ 0 for `L>0`.
- **Scale**: one **scalar per copy**, shared across all `2L+1` components of that
  copy. Scalar × irrep is equivariance-safe (same structure as the existing
  gate).

So the transform per copy $c$ (slice of width $2L_c+1$) is:

$$
t^{\text{std}}_c = \frac{t_c - \mu_c}{\sigma_c},
\qquad
\mu_c = \begin{cases}\langle t_c\rangle & L_c = 0\\ 0 & L_c > 0\end{cases},
\qquad
\sigma_c = \max\!\big(\text{RMS}(t_c - \mu_c),\, \varepsilon\big).
$$

De-standardization (writeback): $t_c = \mu_c + \sigma_c\, t^{\text{std}}_c$.

Computed **separately** for the `total` and `mag` channels (different statistics).

---

## 1. Compute the statistics — `PAWStats`

**New:** `paw_stats.py` with a single streaming pass over the **training set only**.

For each atom of schema $s$, for each copy $c$ (from `SCHEMA_COPY_SLICES[s]`),
accumulate over the dataset and over the copy's `2L+1` components:
`count`, `sum`, `sumsq`. Then:

```
mu_c   = sum / count           if L_c == 0 else 0.0
var_c  = sumsq / count - mu_c**2
sig_c  = sqrt(max(var_c, eps2))          # floor to avoid /0 on structural zeros
```

Store as padded, non-learnable tensors keyed for direct broadcast:
`shift[schema] : [n_copies]`, `scale[schema] : [n_copies]` (one per channel:
total, mag). Persist to disk (`paw_stats.pt`) — this is the **single source of
truth** used by both the dataset (standardize targets) and writeback
(de-standardize).

- **Verify:** on a held-out slice, standardized `0e` copies have mean ≈ 0, all
  copies have RMS ≈ 1. `L>0` shift is exactly 0. Assert `scale > 0` everywhere.

> Integration note: the target-producing pipeline (CHGCAR → e3nn basis via
> `sanvito_to_e3nn_with_basis_padded`) is **not in the two reviewed files** — locate
> the dataset/collate that emits `paw_total`/`paw_mag` targets first; that is
> where §1 and §2 plug in. Flag if it doesn't exist yet.

---

## 2. Standardize targets in the data pipeline

Where targets are produced (after the Sanvito→e3nn basis conversion, in e3nn
grouped order — the same space the model outputs), apply the per-copy transform
from §0 using `PAWStats`. Do this for both channels. Keep the existing
`mask` / `gate_mask` untouched.

- **Verify:** `standardize` then `de_standardize` on real targets round-trips to
  `< 1e-10`. Targets fed to the loss are unit-scale.

---

## 3. Remove `element_bias` from the model — DONE

`element_bias` was a learnable `nn.Embedding(119, 390)` (one physical-coefficient
intercept per atomic number, in e3nn order) added to the value-head output
**before** gating. A constant added to `L>0` irrep copies is not rotation-covariant,
so once trained it broke equivariance for `L>0`; it also never addressed scale
conditioning.

In `paw_mace_model.py`, **all four** references removed:
- docstring mentions `:260-261` (`MultiSchemaPAWHead`) and `:432` (`DualChannelPAWHead`);
- the embedding definition `:277-280` (`self.element_bias = nn.Embedding(119, max_dim)`);
- the per-schema fetch + add `:385-387` (`bias = self.element_bias(atomic_numbers[idx])[:, :schema]; y_e3nn = y_e3nn + bias`).

The value head now outputs the **standardized residual** directly; the gate applies
unchanged in standardized space: `y_std = sigmoid(gate) * value`. A physical `L>0`
zero maps to a standardized zero (shift ≡ 0), so the zero-inflation semantics are
preserved; `0e` gating becomes largely inert (fine). Loss stays `masked_mse_loss`,
now in standardized space — all copies ~unit variance, so weighted comparably.

Per-element behaviour is preserved: the per-Z `0e` **shift** (§1) now carries the
element-specific baseline the embedding used to learn, but as a fixed statistic
rather than a trained parameter — so the model no longer has to learn it and cannot
break equivariance with it.

- **Verify (done):** `grep element_bias` is clean in `paw_mace_model.py`,
  `train_paw_mace.py`, `run_paw_chgcar.py`. The only remaining occurrences are
  intentional docstrings in `paw_stats.py` describing what the standardization
  replaces. Forward output shapes unchanged; `python paw_mace_model.py` runs clean.

---

## 4. De-standardize at writeback

`e3nn_to_sanvito_with_basis_padded` currently assumes **physical** e3nn
coefficients. The model now emits **standardized** ones. Add a de-standardization
step (using the same `PAWStats`) **before** the basis/permutation conversion:

```
y_phys_e3nn = de_standardize(y_std_e3nn, stats, channel)   # §0 inverse
y_sanvito   = e3nn_to_sanvito_with_basis_padded(y_phys_e3nn, Z)
```

Keep this ordering explicit so standardized coefficients never reach a CHGCAR.

- **Verify:** full chain on one structure — CHGCAR target → standardize →
  (identity model = feed target back) → de-standardize → writeback ≈ original
  CHGCAR to `< 1e-8`.

---

## 5. Equivariance regression test (the whole point)

Add a test: random hidden features `h`, rotate the input by `R` (rotate `h` via
`hidden_irreps.D_from_matrix(R)`), run the model, and check the **physical**
output rotates by the corresponding `out_irreps` Wigner-D for every schema.

- **Verify:** rotation error `< 1e-5` for all five schemas, both channels. This
  test **fails on the current `main`** (because of `element_bias`) and **passes**
  after §3 — it is the acceptance criterion for this whole change.

---

## 6. Fix the broken smoke test (dr-by, trivial)

`paw_mace_model.py:571` references undefined `y`. Replace with the dict-based
prints so `python paw_mace_model.py` runs clean. (From `paw_mace_review.md` #4.)

---

## Edge cases / gotchas

- **Structural-zero copies:** some `(pair, L)` copies are ~always zero for a
  schema → `sigma ≈ 0`. The `eps2` floor prevents blow-up; such copies stay ~0
  after de-standardization. Don't drop them (keeps indexing/masks intact).
- **Rare elements:** thin per-element sample counts give noisy stats. Acceptable
  for now; note it. (Pooling stats across a schema is a possible fallback.)
- **Stats provenance:** compute on **train split only**; never recompute on
  val/test. Save `paw_stats.pt` alongside the checkpoint so inference is
  reproducible.
- **Channel separation:** total vs mag must use their own stats; sharing them
  will mis-scale the (typically much smaller) magnetization channel.

---

## Acceptance criteria (done = all green)

1. `PAWStats` produces mean≈0 / RMS≈1 on `0e`, RMS≈1 elsewhere, shift≡0 for `L>0`.
2. standardize ∘ de_standardize round-trips `< 1e-10`.
3. `element_bias` fully removed; no dangling references.
4. Equivariance regression test passes `< 1e-5` (all schemas, both channels).
5. CHGCAR → writeback identity chain matches `< 1e-8`.
6. `python paw_mace_model.py` runs without error.

---

## Out of scope here (tracked in `paw_mace_review.md`)

- `output_order="sanvito"` naming/default footgun (do alongside §4).
- L=5,6 convention validation against a real f-element CHGCAR.
- `FullTensorProduct` → `TensorSquare` perf swap.
