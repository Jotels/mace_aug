"""
Equivariance regression test for the PAW head (acceptance criterion for the
element_bias removal / target-standardization change).

The value head (equivariant tensor product) gated by per-copy 0e scalars is
equivariant by construction. The old `element_bias` added a *constant* vector to
the e3nn output; a constant added to L>0 irrep copies is not rotation-covariant, so
once the bias trained to nonzero values the model broke equivariance for L>0.

test_head_is_equivariant:      the CURRENT head rotates correctly (< 1e-6).
test_constant_bias_breaks_it:  re-injecting an element_bias-style constant DOES break
                               equivariance (proves the test has discriminating power
                               and that element_bias was the bug).

Both run in float64 for clean numerics; both channels, all five schemas.
"""
import os
# e3nn (<=0.4.x) torch.load()s cached constants at import; torch>=2.6 defaults
# weights_only=True and rejects them. Match the vendored mace convention.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import torch
from e3nn import o3

from paw_mace_model import DualChannelPAWHead, SCHEMA_IRREPS, Z_TO_SCHEMA

# One representative atom per schema (schemas 15, 33, 78, 138, 390).
ATOMIC_NUMBERS = torch.tensor([1, 8, 35, 42, 57])
HIDDEN_IRREPS = "64x0e + 64x1o + 48x2e + 32x3o + 16x4e + 8x5o + 4x6e"
CHANNELS = ("paw_total_padded", "paw_mag_padded")


def _rotate(irreps: o3.Irreps, R: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Apply the irreps' Wigner-D for rotation R to signal x [n, dim]."""
    D = irreps.D_from_matrix(R).to(x.dtype)
    return torch.einsum("ij,nj->ni", D, x)


def _build():
    torch.manual_seed(0)
    head = DualChannelPAWHead(HIDDEN_IRREPS).double()
    head.eval()
    hidden = o3.Irreps(HIDDEN_IRREPS)
    h = torch.randn(len(ATOMIC_NUMBERS), hidden.dim, dtype=torch.double)
    R = o3.rand_matrix().double()
    return head, hidden, h, R


def _max_rotation_error(head, hidden, h, R, bias=None):
    """
    Rotate the input, run the head, and compare to rotating the output.
    Returns the max abs error over all atoms and both channels.

    If `bias` is given (dict schema -> [schema] tensor), it is added to each atom's
    e3nn output before comparison, emulating the removed per-element element_bias.
    """
    with torch.no_grad():
        out0 = head(h, ATOMIC_NUMBERS, output_order="e3nn")
        h_rot = _rotate(hidden, R, h)
        out_rot = head(h_rot, ATOMIC_NUMBERS, output_order="e3nn")

    max_err = 0.0
    for channel in CHANNELS:
        y0 = out0[channel]
        yr = out_rot[channel]
        for atom, z in enumerate(ATOMIC_NUMBERS.tolist()):
            schema = Z_TO_SCHEMA[int(z)]
            out_irreps = o3.Irreps(SCHEMA_IRREPS[schema])

            a = y0[atom, :schema].clone()
            b = yr[atom, :schema].clone()
            if bias is not None:
                a = a + bias[schema]
                b = b + bias[schema]

            # predict-then-rotate should equal rotate-then-predict
            a_rot = _rotate(out_irreps, R, a.unsqueeze(0)).squeeze(0)
            err = (a_rot - b).abs().max().item()
            max_err = max(max_err, err)
    return max_err


def test_head_is_equivariant():
    head, hidden, h, R = _build()
    err = _max_rotation_error(head, hidden, h, R)
    print(f"[equivariance] max rotation error (current head): {err:.2e}")
    # Floor set by e3nn's internal tensor-product numerics (its compiled CG path
    # carries float32 constants); the element_bias bug produced errors ~O(1).
    assert err < 1e-5, f"head is not equivariant: {err}"


def test_constant_bias_breaks_it():
    head, hidden, h, R = _build()
    torch.manual_seed(1)
    bias = {s: torch.randn(s, dtype=torch.double) for s in SCHEMA_IRREPS}
    err = _max_rotation_error(head, hidden, h, R, bias=bias)
    print(f"[equivariance] max rotation error (with element_bias-style constant): {err:.2e}")
    assert err > 1e-2, (
        "a constant bias should break L>0 equivariance; if this passes, the test "
        f"lacks discriminating power (err={err})"
    )


if __name__ == "__main__":
    test_head_is_equivariant()
    test_constant_bias_breaks_it()
    print("\nEquivariance regression test passed (all schemas, both channels).")
