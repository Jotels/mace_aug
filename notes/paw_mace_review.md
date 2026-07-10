# PAW-MACE — Honest Review

Review of `paw_mace_model.py` and `paw_basis_transform.py`. See
`paw_mace_model_summary.md` for what the code does and
`paw_augmentation_occupancies.md` for the underlying physics.

---

## Overall

Genuinely well-thought-out code. The core design decisions are the right ones:

- Predict in the **e3nn irrep basis** (equivariant by construction).
- **Decouple** the ordering permutation from the basis rotation $Q_L$ — two
  independent convention mismatches, handled separately.
- Derive $Q_L$ **empirically** (least-squares fit + SVD projection to the nearest
  orthogonal matrix) instead of hand-transcribing convention tables.
- Import-time invariant `Irreps(schema).dim == schema`, plus a coefficient
  roundtrip test.
- **Scalar-per-copy gate** for zero-inflation — equivariance-safe.

Whoever wrote this understood both the physics and e3nn. Above the usual bar for
ML-for-DFT glue code. There is one real bug and several sharp edges.

---

## 🔴 Blocker: `element_bias` breaks equivariance for L>0

**Where:** `paw_mace_model.py:279` (definition) and `:386-387` (use).

```python
y_e3nn = y_e3nn + bias   # bias spans ALL components, including 1o/2e/3o/...
```

The bias is a free `Embedding(119, 390)` vector per element, added across every
component of the output. Adding a **fixed constant vector** to a non-scalar irrep
is equivariant *only if that vector is zero*: under a rotation $R$ the prediction
transforms as $D(R)\,y$, but the constant bias does not rotate, so

$$
D(R)\,y + b \;\neq\; D(R)\,(y + b) \qquad \text{unless } b = 0 \text{ in every } L>0 \text{ block.}
$$

The only rotation-invariant constant living in a nontrivial irrep is $0$.

It is zero-initialized, so it *starts* equivariant, but nothing constrains it —
gradients will pull the $L>0$ entries off zero to fit the data, silently
destroying the equivariance guarantee that is the entire point of the
architecture. Physically the bias is only meaningful for the `0e` copies anyway
(a free-atom baseline is spherically symmetric; $L>0$ averages to zero by
symmetry).

**Fix:** restrict the bias to scalar components — build it in the
`n_scalar_copies × 0e` subspace per schema, or zero and freeze the non-`0e`
columns. Change this before any training run.

---

## 🟡 Sharp edges

### 1. `output_order="sanvito"` is a footgun
The model's `"sanvito"` branch applies the **permutation only** — no $Q_L$ — yet
`PAWMACEModel.forward` **defaults** to it (`:526`). Correct CHGCAR writeback is
the basis-aware `e3nn_to_sanvito_with_basis_padded`. Two things named "sanvito"
that differ by an orthogonal rotation is an accident waiting to happen.
**Fix:** drop the model-side `"sanvito"` branch, or rename it
`"sanvito_perm_only"` and default to `"e3nn"`.

### 2. L=5,6 convention is an untested assumption
`sanvito_real_sh` admits Sanvito's reference only defines $L\le4$; for $L=5,6$ it
*guesses* the convention is e3nn evaluated at permuted axes `[y,z,x]`. Affects
only schema 390 ($d\otimes f$, $f\otimes f$ pairs). If the guess is wrong those
coefficients are silently mis-rotated — and the roundtrip test **cannot** catch
it, because it is self-consistent by construction.
**Fix:** validate against one real CHGCAR for an f-element (La/Ce/U…) before
trusting schema-390 output.

### 3. `FullTensorProduct(seed, seed)` is expensive and redundant — ✅ DONE
Multiplicities multiply (e.g. `32x0e ⊗ 32x1o → 1024x1o`), producing a very large
intermediate before `to_out` collapses it; and being a *square* of the same
features, the antisymmetric couplings are wasted work.
**Fixed:** swapped to `o3.TensorSquare` (129,600 → 64,980 intermediate dim, exact
2×). See `paw_readout_tensor_product.md` for the full readout/ℓ_max analysis —
which also found that `max_ell=2` made schema-390 `5o`/`6e` **structurally zero**;
resolved by setting `max_ell=3` (seed ℓ=3 now live, degree-2 reaches L=6).

### 4. Broken smoke test
`paw_mace_model.py:571` references `y`, which is undefined → `NameError` under
`__main__`. Leftover from a refactor (the head now returns a dict). Trivial, but
the self-test does not currently run.

### 5. Per-atom Python loop
Schema lookup (`:371-375`) runs every forward. Fine for now; precompute/cache
`schemas` on the batch if it appears in a profile.

---

## Verified correct

- Schema dims, channel-pair → $L$ decomposition, and parity $=(-1)^L$ all check
  out (verified schema 15 by hand: 15 coeffs = `4x0e + 2x1o + 1x2e`).
- The gate is genuinely equivariance-safe (scalar × whole irrep copy).
- `build_permutations` inverse construction and the e3nn grouping order are
  consistent with `o3.Linear` output ordering.
- $Q_L$ via lstsq → SVD is a robust way to absorb any within-$L$ orthogonal
  convention mismatch — better than transcribing tables.

---

## Suggested order of work

1. Fix `element_bias` (scalar-only mask). **Blocker.**
2. Fix the `"sanvito"` default / naming footgun. Trivial.
3. Fix the broken smoke test. Trivial.
4. Validate L=5,6 convention against a real f-element CHGCAR. Needs data.
5. Swap `FullTensorProduct` → `TensorSquare`. Needs a perf check.
