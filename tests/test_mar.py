import numpy as np

from generators.mar import MAR, MARModel, pacf_to_ar, second_order_radius


def test_pacf_gives_stationary_ar():
    rng = np.random.default_rng(0)
    for _ in range(200):
        phi = pacf_to_ar(rng.uniform(-0.99, 0.99, rng.integers(1, 12)))
        assert np.abs(np.roots(np.r_[1.0, -phi][::-1])).min() > 1  # roots of 1 - sum phi_i z^i outside the unit circle


def test_second_order_radius_matches_kronecker():
    rng = np.random.default_rng(1)
    for _ in range(20):
        k, p = 3, int(rng.integers(1, 5))
        coefs, w = rng.uniform(-1.2, 1.2, (k, p)), rng.dirichlet(np.ones(k))
        comp = [np.vstack([c, np.eye(p)[:-1]]) for c in coefs]
        exact = np.abs(np.linalg.eigvals(sum(wi * np.kron(a, a) for wi, a in zip(w, comp)))).max()
        assert np.isclose(second_order_radius(w, coefs, iters=3000, tol=1e-12), exact, rtol=1e-3)


def test_stationary_mean_and_prefix_equivalence():
    """A fixed model: the series mean matches the mixture mean, and short draws match long prefixes."""
    model = MARModel(weights=np.array([0.7, 0.3]), intercepts=np.array([1.0, -2.0]), noise_scales=np.array([0.5, 1.5]),
                     coefs=np.array([[0.6, -0.2], [0.3, 0.0]]), innovation="normal")
    gen = MAR()
    gen.sample_model = lambda rng: model
    rng = np.random.default_rng(2)
    mean = model.weights @ model.intercepts / (1 - model.weights @ model.coefs.sum(1))
    short = np.stack([gen.sample(8, rng).values for _ in range(4000)])
    long = np.stack([gen.sample(800, rng).values[:8] for _ in range(4000)])
    for x in (short, long):
        assert np.abs(x.mean(0) - mean).max() < 0.1
    # variance ~3.6: each entry has standard error ~0.1 at 4000 draws, so 0.4 is ~3 sd of the difference
    assert np.abs(np.cov(short.T) - np.cov(long.T)).max() < 0.4


def test_sampled_models_are_second_order_stationary():
    gen, rng = MAR(), np.random.default_rng(3)
    for _ in range(100):
        m = gen.sample_model(rng)
        assert len(m.weights) == 1 or second_order_radius(m.weights, m.coefs) < 0.999
