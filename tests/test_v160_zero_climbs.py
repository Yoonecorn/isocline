"""The search for the zero of a contrast (`evidence._zero`) never ends lower than it starts."""
import numpy as np
import pytest
from isocline import evidence as ev

# A state of 185 cells of a colon atlas in which two of eight donors have 170: groups of genes by effect, log variance, log distance from zero and log donor variance; a tenth of the genes in each
GENES = np.array([
    [-1.2, 2.01, -1.03, 1.05, 171],
    [-1.41, -2.45, 3.24, -1.73, 63],
    [5.45, 1.72, 1.38, 0.98, 17],
    [0.74, 0.38, -1.35, -0.06, 58],
    [-0.03, -0.02, -5.39, -0.22, 24],
    [-1.23, 1.04, -0.04, 0.92, 212],
    [-1.41, 0.15, 1.01, 0.88, 233],
    [-1.45, -0.82, 2.04, 0.78, 160],
    [-0.74, -0.68, 0.16, -0.33, 107],
    [-1.26, -1.48, 2.14, -0.53, 115],
])


def _likelihood(c, b, var, far, E, s2):
    t = var[:, None] + s2[None] * E[:, None]
    L = -0.5 * (np.maximum(far * var + c * (c - 2.0 * b[:, 0]), 0.0)[:, None] / t + np.log(t))
    top = L.max(axis=1, keepdims=True)
    L = np.maximum(np.exp(L - top), 1e-35)
    share = ev._most_likely(L, 1e-2, None)
    if share[0] < 0.5:
        share = np.r_[0.5, 0.5 * share[1:] / share[1:].sum()]
    return float(np.sum(top[:, 0] + np.log(L @ share)))


@pytest.mark.parametrize("backend", ["cpp", "numpy"])
def test_v160_zero_search_climbs(backend):
    lib = ev._lib(backend)
    if backend == "cpp" and lib is None:
        pytest.skip("requires native library")
    each = np.repeat(GENES[:, :4], GENES[:, 4].astype(int), axis=0)
    b, var, far, E = each[:, :1].copy(), *(np.exp(x) for x in each[:, 1:].T)
    s2 = ev.EFFECT_SD ** 2
    for sign in (1.0, -1.0):
        c = float(ev._zero(sign * b, var, far, E, s2, lib)[0])
        assert -3.0 < sign * c < 0.0  # most effects lie between -2 and -1
        assert _likelihood(c, sign * b, var, far, E, s2) > _likelihood(0.0, sign * b, var, far, E, s2) + 100.0


# A state of a sparse cohort in which most genes seem to change, in groups as above
SPREAD = np.array([
    [3.13, 3.16, -0.76, 1.99, 50], [-3.26, 1.36, 1.29, 1.72, 136], [0.94, 5.01, -3.14, 2.11, 21], [4.07, 1.49, 1.47, 1.64, 315],
    [-2.07, 2.38, -0.56, 1.94, 88], [-1.68, 3.3, -1.82, 2.04, 40], [-2.62, 1.78, 0.44, 1.81, 203], [0.04, 1.14, -1.79, 1.18, 56],
    [0.17, 1.91, -3.47, 1.59, 7], [1.54, 1.11, 0.35, 1.2, 46], [3.61, 2.13, 0.56, 1.8, 129], [0.0, 1.15, -5.41, 1.19, 13],
])


def test_v160_zero_search_does_not_creep_at_the_top(monkeypatch):
    each = np.repeat(SPREAD[:, :4], SPREAD[:, 4].astype(int), axis=0)
    b, var, far, E = each[:, :1].copy(), *(np.exp(x) for x in each[:, 1:].T)
    s2, solve, count = ev.EFFECT_SD ** 2, ev._most_likely, []
    monkeypatch.setattr(ev, "_most_likely", lambda *a: count.append(1) or solve(*a))
    c = ev._zero(b, var, far, E, s2, None)
    assert len(count) < 15  # one per step; it took 57 when shortened steps that gain nothing were taken all the same
    lib = ev._lib("auto")
    if lib is not None:
        np.testing.assert_allclose(ev._zero(b, var, far, E, s2, lib), c, atol=1e-6)
