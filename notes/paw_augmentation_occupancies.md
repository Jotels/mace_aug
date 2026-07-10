# PAW Augmentation Occupancies

Notes on what the augmentation occupancies are, their shape, their role (especially
the kinetic-energy connection), and — crucially — how they evolve during the SCF cycle.

---

## 1. Definition: the one-center density matrix $D_{ij}$

In PAW the smooth pseudo wavefunctions $\tilde\psi_n$ live on the plane-wave grid.
Near the nucleus they are deliberately soft and carry *none* of the sharp
all-electron structure. That structure is recovered through the **projectors**
$\tilde p_i^a$, and everything the code needs from them is collapsed into one
per-atom object — the **atomic density matrix**, a.k.a. the *augmentation
occupancies*:

$$
D^a_{ij} \;=\; \sum_n f_n \,\langle \tilde\psi_n | \tilde p^a_i\rangle\,
                       \langle \tilde p^a_j | \tilde\psi_n\rangle .
$$

- $a$ = atom, $i=(n,\ell,m)$ = partial-wave / projector channel.
- $f_n$ = band occupation (Fermi–Dirac / smearing weight × k-point weight).
- $\langle \tilde p^a_i | \tilde\psi_n\rangle$ = projector overlap ("how much of
  projector $i$ is in band $n$").

Read it as: **the density matrix of the system, expressed in the local
partial-wave basis inside the augmentation sphere of atom $a$.** It is the only
wavefunction-dependent quantity the one-center machinery ever sees.

---

## 2. Shape

- Per atom: an $N_i \times N_i$ matrix, where
  $N_i = \sum_{\text{channels } j}(2\ell_j + 1)$ is the number of projectors on
  that atom (GPAW: `setup.ni`).
- Hermitian/symmetric ⇒ stored **packed** as $N_i(N_i+1)/2$ numbers.
- With spin: $(n_\text{spin}, N_i, N_i)$, or packed
  $(n_\text{spin}, N_i(N_i+1)/2)$.

In GPAW this is exactly `D_asp` — a dict over atoms `a` with index
`(spin, packed_pair)`.

**Ragged across species** — this matters for ML targets:

| species (typical setup) | partial-wave channels | $N_i$ |
|---|---|---|
| H  | $1s$ (+ maybe extra $s$) | ~1–2 |
| O  | $2s, 2p$                 | ~4–8 |
| Fe | $s, p, d$                | ~9–18 |

So the dimensionality of the per-atom target is fixed by the element's projector
count, not by anything global.

---

## 3. Core idea: $D_{ij}$ drives *all* one-center corrections

Every all-electron observable in PAW is assembled as

$$
\langle O \rangle \;=\;
\underbrace{\langle \tilde O \rangle_\text{grid}}_{\text{smooth, plane waves}}
\;+\; \sum_a \Big(\underbrace{O^a_\text{AE}}_{\text{all-electron 1-center}}
                 - \underbrace{O^a_\text{PS}}_{\text{pseudo 1-center}}\Big).
$$

The two one-center pieces are **not** rebuilt from wavefunctions each step. The
partial waves $\phi_i$ (AE) and $\tilde\phi_i$ (PS) are *fixed functions frozen
into the PAW setup*, so their operator matrix elements are just precomputed
numbers. The only live input is $D^a_{ij}$, which is contracted against those
stored numbers.

### 3a. Kinetic energy (the clean, linear case)

Because $\phi_i, \tilde\phi_i$ are fixed, the one-center KE matrix elements are
constants stored in the setup:

$$
\Delta T^a \;=\; \sum_{ij} D^a_{ij}\,
\Big(\underbrace{\langle \phi_i|-\tfrac12\nabla^2|\phi_j\rangle}_{\text{AE}}
   - \underbrace{\langle \tilde\phi_i|-\tfrac12\nabla^2|\tilde\phi_j\rangle}_{\text{PS}}\Big)
\;\equiv\; \sum_{ij} D^a_{ij}\, \Delta K^a_{ij}.
$$

$\Delta K^a_{ij}$ is a fixed per-setup array (GPAW packs it as `setup.K_p`, with
a separate frozen-core KE constant `Kc`). The total kinetic energy is then

$$
T \;=\; \sum_n f_n \langle \tilde\psi_n|-\tfrac12\nabla^2|\tilde\psi_n\rangle
      \;+\; \sum_a \Delta T^a .
$$

So the augmentation occupancies are the **only wavefunction-dependent input
needed to restore the sharp near-nuclear kinetic energy that the plane-wave grid
cannot represent.** This is the sense in which they are "about kinetic energy":
the plane-wave $T$ is systematically wrong near the core, and $\sum_a \sum_{ij}
D^a_{ij}\Delta K^a_{ij}$ is the exact correction.

Note this term is **linear in $D$** — its derivative w.r.t. $D$ is a constant.
Hold on to that; it is what makes KE the "easy" one-center term.

### 3b. Density, electrostatics, XC (the nonlinear cases)

The same contraction pattern rebuilds:

- **One-center densities:** $n^a(\mathbf r) = \sum_{ij} D^a_{ij}\,\phi_i(\mathbf r)\phi_j(\mathbf r)$
  (AE) and $\tilde n^a = \sum_{ij} D^a_{ij}\,\tilde\phi_i\tilde\phi_j$ (PS).
- **Compensation charge:** $D^a_{ij}$ sets the multipole moments $Q^a_L$ of the
  augmentation charge, which fix the compensation charge $\hat n$ that forces the
  pseudo and AE electrostatics to agree outside the sphere.
- **Hartree and XC one-center energies:** functionals of $n^a[D]$ and
  $\tilde n^a[D]$ — these are **nonlinear in $D$**.
- **Kinetic energy density $\tau(\mathbf r)$** for meta-GGAs is reconstructed
  inside the spheres from $D^a_{ij}$ and the partial-wave gradients.

---

## 4. What happens to $D_{ij}$ during the SCF cycle

This is the part worth internalizing: **the augmentation occupancies are not
static — they are a dynamical variable of the self-consistent loop, on the same
footing as the pseudo density $\tilde n$.**

### 4a. They sit inside a self-consistency loop

$$
\tilde\psi_n \;\xrightarrow{\;\text{project}\;}\; D^a_{ij}
\;\xrightarrow{\;\partial E/\partial D\;}\; \Delta H^a_{ij}
\;\xrightarrow{\;\text{nonlocal PAW term}\;}\; \hat H
\;\xrightarrow{\;\text{diagonalize}\;}\; \tilde\psi_n \;\to\; \dots
$$

At each iteration new wavefunctions → new projector overlaps → new $D^a_{ij}$.
The PAW Hamiltonian acquires a **nonlocal correction built from $D$**:

$$
\hat H \;=\; \hat{\tilde H} \;+\; \sum_a \sum_{ij}
|\tilde p^a_i\rangle\, \Delta H^a_{ij}\, \langle \tilde p^a_j| ,
\qquad
\Delta H^a_{ij} \;=\; \frac{\partial \big(\Delta E^a[D]\big)}{\partial D^a_{ij}} .
$$

Decomposing $\Delta H^a_{ij}$ by the terms of §3:

- **KE part** $\Delta K^a_{ij}$ — *constant* (since $\Delta T^a$ is linear in
  $D$). It never changes during SCF; it's baked into the setup.
- **Hartree + XC parts** — *depend on the current $D$* (nonlinear), so
  $\Delta H^a_{ij}$ is recomputed every iteration from the current one-center
  densities/potentials.

So the KE correction is the stable backbone; the electrostatic/XC pieces are what
actually make the loop nonlinear and require iterating to self-consistency.

### 4b. What makes them change between iterations

Two independent channels:

1. **Wavefunctions change:** the $\langle \tilde p_i|\tilde\psi_n\rangle$
   overlaps evolve as the orbitals relax → $D$ moves even at fixed occupations.
2. **Occupations change:** for metals/smeared systems the Fermi level and hence
   $f_n$ shift each step → $D$ moves even at fixed orbitals. (Charge transfer
   between atoms shows up directly as redistribution of $D$.)

### 4c. They are mixed, not just overwritten

Because $D$ is a genuine SCF variable, naively slamming in the freshly projected
$D^\text{out}$ each iteration would be as unstable as slamming in a raw output
density. So the density mixer treats the atomic density matrices on the **same
footing as the pseudo density**: GPAW mixes the pair `(ñ, D_asp)` together
(Pulay/Kerker-type), VASP likewise mixes the on-site occupancies alongside the
plane-wave density. The mixing metric/preconditioner spans both the grid density
and the $D_{ij}$ blocks. Practical consequence: $D$ carries SCF history and is
part of what "converged" is measured on.

### 4d. Convergence and stationarity

At self-consistency $D^\text{out} = D^\text{in}$ (to the SCF tolerance), i.e. the
density matrix is a fixed point of project → build Hamiltonian → diagonalize →
project. Only *then* are the one-center energies (including $\Delta T^a$),
forces, and stresses physically meaningful. Reading $D$ off before convergence
gives you an intermediate, history-dependent, mixer-dependent object — **not** a
property of the material.

> **Implication for ML / MACE targets:** the augmentation occupancies (and any
> quantity derived from them, e.g. $\Delta T^a$) are only well-defined as
> *converged* SCF outputs. Anything you learn or predict must be the fixed-point
> $D^a_{ij}$, and its dimensionality is per-atom and species-dependent
> ($N_i$, ragged). The KE correction $\sum_{ij} D^a_{ij}\Delta K^a_{ij}$ is an
> especially clean per-atom scalar target because it is *linear* in the learned
> matrix and its coefficient matrix $\Delta K^a_{ij}$ is a fixed, tabulated
> property of the element's PAW setup.

---

## 5. One-paragraph summary

The augmentation occupancies $D^a_{ij} = \sum_n f_n \langle\tilde\psi_n|\tilde p_i^a\rangle
\langle\tilde p_j^a|\tilde\psi_n\rangle$ are the per-atom density matrix in the
partial-wave basis, shape $N_i\times N_i$ (packed, per spin), $N_i$ set by the
element. They are the sole live input to every one-center PAW correction — most
transparently the kinetic-energy correction $\Delta T^a = \sum_{ij}
D^a_{ij}\Delta K^a_{ij}$ that restores the near-nuclear $T$ the plane-wave grid
misses. They are not static: they are a self-consistent variable that changes
each SCF iteration (via both orbital relaxation and occupation shifts), enters the
Hamiltonian through $\Delta H_{ij} = \partial E/\partial D_{ij}$, is density-mixed
alongside $\tilde n$, and is only physically meaningful once the SCF loop reaches
its fixed point.
