"""CPU SLIC starting points: our fast, low-memory version must give exactly what skimage gives,
so segmentations (and published results) do not change. If a scikit-image update makes these
fail, its algorithm changed: compare the two before touching mask_centroids().
Run with:  python -m pytest tests/test_slic_seeding.py -q
"""
import os
import sys
import tracemalloc

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from skimage.segmentation import slic
from skimage.segmentation.slic_superpixels import _get_mask_centroids

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from obia_engine import ObiaEngine, _nearest_centers, mask_centroids  # noqa: E402


def make_mask(kind, h=300, w=340):
    rr, cc = np.mgrid[0:h, 0:w]
    if kind == "full":
        return np.ones((h, w), bool)
    if kind == "tilted":          # an orthomosaic's rotated footprint
        return np.abs(rr - h / 2) + np.abs(cc - w / 2) < 0.45 * h
    if kind == "islands":
        return ((rr // 60 + cc // 60) % 2 == 0) & (rr % 60 > 7)
    return np.random.default_rng(4).random((h, w)) < 0.3   # speckle


@pytest.mark.parametrize("kind", ["full", "tilted", "islands", "speckle"])
@pytest.mark.parametrize("n", [1, 2, 3, 50, 400, 3000])
def test_same_starting_points_as_skimage(kind, n):
    mask = make_mask(kind)
    want, want_steps = _get_mask_centroids(np.ascontiguousarray(mask.view("u1")[None]), n, True)
    got, steps = mask_centroids(mask, n)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(steps, want_steps)


def test_more_segments_than_pixels():
    mask = np.zeros((20, 20), bool)
    mask[3:6, 4:9] = True
    want, want_steps = _get_mask_centroids(mask.view("u1")[None].copy(), 50, True)
    got, steps = mask_centroids(mask, 50)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(steps, want_steps)


def test_ties_go_to_the_lowest_index():
    # 40 centers on one circle: the middle point is equally near all of them, more than the
    # tree search asks for at first.
    grid = np.stack(np.meshgrid(np.arange(-65, 66), np.arange(-65, 66)), -1).reshape(-1, 2)
    ring = grid[(grid ** 2).sum(1) == 65 ** 2].astype(float)
    assert len(ring) > 16
    ring = np.random.default_rng(0).permutation(ring)
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
    np.testing.assert_array_equal(_nearest_centers(pts, ring), cdist(pts, ring, "sqeuclidean").argmin(1))


@pytest.mark.parametrize("sigma", [0, 1.5])
def test_segment_image_matches_skimage_slic(sigma):
    from scipy.ndimage import gaussian_filter
    mask = make_mask("tilted")
    rng = np.random.default_rng(1)
    img = gaussian_filter(rng.normal(0, 1, (3,) + mask.shape), (0, 6, 6))
    img = np.clip(110 + 300 * img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    e = ObiaEngine()
    e.ortho_data, e.valid_mask = img, mask
    got, _ = e.segment_image(300, 0.15, sigma, force_device="cpu")
    f = np.transpose(img, (1, 2, 0)).astype(np.float32) / np.float32(255)
    if sigma:
        f = gaussian_filter(f, [sigma, sigma, 0])
    raw = slic(f, n_segments=300, compactness=15.0, sigma=0, start_label=1, mask=mask)
    want = e._absorb_mask_fragments(np.where(mask, raw, 0).astype(np.int32))
    assert got.max() > 100
    np.testing.assert_array_equal(got, want)


def test_many_segments_need_little_memory():
    # skimage's version would hold 30,000 x 30,000 distances here (over 10 GB at its peak).
    tracemalloc.start()
    try:
        centers, steps = mask_centroids(np.ones((1000, 1000), bool), 30000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert centers.shape == (30000, 3) and 3 < max(steps) < 7
    assert peak < 500e6
