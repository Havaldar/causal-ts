import numpy as np

from generators.kernel_synth import RBF, KernelSynth, Matern, Periodic, RationalQuadratic, sample_gp


def test_kernels_normalised():
    gen, rng = KernelSynth(), np.random.default_rng(0)
    for _ in range(200):
        assert np.isclose(gen.sample_params(rng)(np.zeros(1))[0], 1.0)


def test_matern_limits():
    tau = np.linspace(0, 10, 50)
    assert np.allclose(Matern(2.0, 0.5)(tau), np.exp(-tau / 2.0))
    assert np.allclose(Matern(2.0, 1.5)(tau), (1 + np.sqrt(3) * tau / 2) * np.exp(-np.sqrt(3) * tau / 2))


def test_periodic_has_no_constant_part():
    k, tau = Periodic(24.0, 0.7), np.linspace(0, 24, 24001)[:-1]
    assert np.isclose(k(np.zeros(1))[0], 1.0) and abs(k(tau).mean()) < 1e-6


def test_prefix_equivalence():
    """sample_gp(k, n) and sample_gp(k, m)[:n] have the same covariance K_n."""
    rng, n, reps = np.random.default_rng(1), 32, 20000
    kernel = 0.5 * RBF(8.0) + 0.3 * Periodic(7.3, 1.0) * RBF(50.0) + 0.2 * RationalQuadratic(3.0, 1.0)
    target = kernel(np.abs(np.subtract.outer(np.arange(n), np.arange(n))).astype(float))
    for length in (n, 16 * n):
        xs = np.stack([sample_gp(kernel, length, rng)[:n] for _ in range(reps)])
        assert np.abs(xs.T @ xs / reps - target).max() < 0.05


def test_grammar_kernels_embed_exactly():
    """Every composed kernel decays, so one circulant draw needs no clipping."""
    gen, rng = KernelSynth(), np.random.default_rng(2)
    for _ in range(300):
        k, m = gen.sample_params(rng), 2048
        while True:
            lam = np.fft.hfft(k(np.arange(m // 2 + 1, dtype=float)), m)
            if lam.min() >= -1e-8 * lam.max():
                break
            m *= 2
            assert m <= 2**20, k


def test_kernel_as_params():
    """A hand-written kernel is a valid params object: same seed, same noise, different kernel."""
    gen = KernelSynth()
    a = gen.generate_from(RBF(5.0), 256, seed=1).values
    b = gen.generate_from(RBF(5.0) + 0.0 * Periodic(24.0, 1.0) * RBF(100.0), 256, seed=1).values
    assert np.allclose(a, b)


def test_overrides_do_not_leak():
    a = KernelSynth(grammar={"Term": [("Trend", 1.0)]})
    assert KernelSynth().grammar["Term"] != a.grammar["Term"]
    assert "Periodic" not in repr(a.sample_params(np.random.default_rng(0)))
