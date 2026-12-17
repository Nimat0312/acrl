import numpy as np
import pytest
from scipy import ndimage

from acrl.complexity import ComplexityNormalizer, compute_shc, compute_tbc


def test_tbc_zero_for_empty_workspace():
    assert compute_tbc(np.zeros((32, 32), dtype=bool)) == 0.0


def test_tbc_scale_invariance():
    """TBC divides sum(L_i^2/w_i) ~ s by sqrt(Area) ~ s, so it is scale-invariant (Eq. 1)."""
    yy, xx = np.mgrid[0:80, 0:80]
    mask = np.exp(-(((xx - 40) / 22.0) ** 2 + ((yy - 40) / 14.0) ** 2)) > 0.45
    tbc_1 = compute_tbc(mask, pixel_size=1.0)
    mask_up = ndimage.zoom(mask.astype(float), 2, order=3) > 0.45
    tbc_2 = compute_tbc(mask_up, pixel_size=0.5)
    assert tbc_1 > 0
    assert abs(tbc_1 - tbc_2) / tbc_1 < 0.20


def test_tbc_narrow_corridor_exceeds_square():
    """A narrow corridor of equal area has larger L^2/w than a compact square."""
    square = np.zeros((64, 64), dtype=bool)
    square[20:44, 20:44] = True  # 24x24
    corridor = np.zeros((64, 64), dtype=bool)
    corridor[28:36, 8:80 - 8] = True  # 8x48
    assert compute_tbc(corridor) > compute_tbc(square)


def test_shc_uniform_flow_has_zero_vorticity():
    flow = np.ones((12, 32, 32, 2), dtype=np.float32) * np.array([1.5, -0.5])
    assert compute_shc(flow) == pytest.approx(0.0, abs=1e-12)


def test_shc_increases_with_spatial_vorticity_and_respects_horizon():
    yy, xx = np.mgrid[0:32, 0:32] / 8.0
    t = np.arange(8)[:, None, None]
    # Time-varying solid-body rotation: u = -w(t)*y, v = w(t)*x -> zeta = 2*w(t)
    u = -np.sin(t) * yy[None]
    v = np.sin(t) * xx[None]
    flow_rot = np.stack([u, v], axis=-1)
    flow_strong = flow_rot * 3.0
    s1 = compute_shc(flow_rot)
    s2 = compute_shc(flow_strong)
    assert s1 > 0
    assert s2 == pytest.approx(3.0 * s1, rel=1e-6)  # zeta scales linearly with amplitude
    # Repeating the full temporal cycle in the horizon leaves the average unchanged.
    flow_long = np.concatenate([flow_rot, flow_rot], axis=0)
    assert compute_shc(flow_long) == pytest.approx(s1, rel=1e-6)


def test_normalizer_maps_min_to_zero_and_percentile_to_eight():
    norm = ComplexityNormalizer.fit([10.0, 20.0, 30.0], [0.01, 0.02, 0.03], percentile=100.0)
    assert norm.normalize_tbc(10.0) == 0.0
    assert norm.normalize_tbc(30.0) == 8.0
    assert norm.normalize_tbc(20.0) == pytest.approx(4.0)
    assert norm.normalize_shc(0.03) == 8.0
