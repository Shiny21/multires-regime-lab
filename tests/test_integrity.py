import numpy as np
from src.wavelets import verify_idwt_roundtrip, causal_wavelet_transform


def test_idwt_roundtrip_tolerance():
    rng = np.random.default_rng(42)
    signal = np.cumsum(rng.normal(0, 1, size=512)) + 100.0
    result = verify_idwt_roundtrip(signal, wavelet="db4", level=3, atol=1e-10)
    assert result["passed"], f"Exceeded error tolerance: {result}"


def test_causal_wavelet_no_lookahead_bias():
    """
    Mutating future prices (t > cutoff) must produce bit-for-bit identical
    wavelet features at t <= cutoff.
    """
    rng = np.random.default_rng(7)
    base = np.cumsum(rng.normal(0, 1, size=200)) + 100.0
    mutated = base.copy()
    cutoff = 120
    mutated[cutoff + 1 :] += 500.0  # Extreme future shock

    d_base, _ = causal_wavelet_transform(base, window_size=64, wavelet="db4", level=3)
    d_mut, _ = causal_wavelet_transform(mutated, window_size=64, wavelet="db4", level=3)

    np.testing.assert_allclose(d_base[: cutoff + 1], d_mut[: cutoff + 1], rtol=0, atol=0)