"""0/1 detections as counts for the count model (`evidence.detection_counts`): the native routine against NumPy, whatever the number of threads, with little memory."""
import tracemalloc
import numpy as np
import pytest
from isocline import evidence as ev


def _state(seed, D=14, G=203, p=2, cells=(3, 60)):
    """One state: genes seen in most cells, in few, in no cell of one arm, in none or in all of some donors."""
    rg = np.random.default_rng(seed)
    X = np.column_stack([np.ones(D), np.arange(D) % 2 == 1, rg.normal(size=(D, 6))]).astype(float)[:, :p]
    donor = np.repeat(np.arange(D), rg.integers(*cells, D))
    depth = np.exp(rg.normal(0.0, 0.4, donor.size))
    rate = np.exp(rg.uniform(-5.0, 2.5, G) + rg.normal(0.0, 0.3, (D, G)))
    rate[1::2, :10] = 0.0
    rate[:, 10] = 0.0
    rate[:3, 11:20] = 50.0
    rate[:, 20:25] = 50.0
    seen = rg.random((donor.size, G)) < -np.expm1(-depth[:, None] * rate[donor])
    C = np.zeros((D, G))
    np.add.at(C, donor, seen.astype(float))
    return np.maximum(seen.sum(axis=1), 1), donor, C, X


def _native():
    lib = ev._lib("cpp")
    if lib is None:
        pytest.skip("requires native library")
    return lib


@pytest.mark.parametrize("seed,p", [(0, 2), (1, 2), (2, 1), (3, 5), (4, 8)])
def test_v160_native_detections_match_numpy(seed, p):
    args = _state(seed, p=p, D=max(14, 3 * p))
    ours, numpy = ev.detection_counts(*args, _native()), ev.detection_counts(*args)
    np.testing.assert_allclose(ours[0], numpy[0], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ours[1], numpy[1], rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(ours[2], numpy[2])


def test_v160_native_information_matches_numpy():
    rg = np.random.default_rng(0)
    X, w = rg.normal(size=(37, 5)), np.exp(rg.normal(size=(37, 131)))
    np.testing.assert_allclose(ev._gram(X, w, _native()), ev._gram(X, w, None), rtol=1e-12, atol=1e-12)


def test_v160_native_detections_do_not_depend_on_threads():
    from isocline._backends import scoped_threads
    lib, args, out = _native(), _state(5, G=1000, p=3), []
    for n in (1, 3, 8):
        with scoped_threads(n):
            out.append(ev.detection_counts(*args, lib))
    for a in out[1:]:
        for x, y in zip(out[0], a):
            np.testing.assert_array_equal(x, y)


def test_v160_native_detections_need_little_memory():
    """Little more than what they return: two numbers per donor and gene (NumPy: more than eight)."""
    lib, args = _native(), _state(6, D=20, G=40_000, cells=(3, 6))
    tracemalloc.start()
    count, off, _ = ev.detection_counts(*args, lib)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.6 * (count.nbytes + off.nbytes)


def test_v160_many_equal_genes_do_not_make_rounding_matter():
    """Genes seen in one cell each have the same variance ratio, often the median: whether rounding puts them above it must not count."""
    rg = np.random.default_rng(0)
    ratio, free = rg.chisquare(6, 4000) / 6 * np.exp(rg.normal(0.0, 0.5, 4000)), np.full(4000, 6.0)
    ratio[:1500] = np.median(ratio)
    scale, df = zip(*(ev._eb_cr2_scale(ratio * (1.0 + 1e-15 * rg.integers(-3, 4, 4000)), free, np.ones(4000, dtype=bool)) for _ in range(8)))
    assert np.ptp(df) < 1e-6
    np.testing.assert_allclose(scale, np.broadcast_to(scale[0], (8, 4000)), rtol=1e-6)
