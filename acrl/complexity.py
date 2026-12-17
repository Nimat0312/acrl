"""Topological Branching Complexity (TBC) and Spatiotemporal Heterogeneity Complexity (SHC).

Implements Eq. (1)/(18) and Eq. (2)/(19) of the paper, plus a linear normalizer
mapping raw complexity measures into the curriculum coordinate range [0, 8].
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize


def skeleton_segment_features(workspace: np.ndarray, pixel_size: float = 1.0):
    """Extract medial-axis corridor segments q_i with lengths L_i and widths w_i.

    The workspace skeleton is computed via morphological thinning. Junction pixels
    (8-connected neighbor count > 2) are removed so that the remaining connected
    components correspond to individual corridor branches between junctions or tips.
    Local full corridor width is 2 * distance-to-boundary along the branch.

    Returns
    -------
    segments : list of (length_m, min_width_m)
    area_m2 : float
        Free-space area of W.
    """
    mask = np.asarray(workspace, dtype=bool)
    area_px = int(mask.sum())
    if area_px == 0:
        return [], 0.0

    skel = skeletonize(mask)
    # 8-connected neighbor count for every skeleton pixel.
    kernel = np.ones((3, 3), dtype=np.int32)
    kernel[1, 1] = 0
    nbr_count = ndimage.convolve(skel.astype(np.int32), kernel, mode="constant", cval=0)
    junctions = skel & (nbr_count > 2)
    branches = skel & ~junctions

    labeled, n_labels = ndimage.label(branches, structure=np.ones((3, 3), dtype=int))
    if n_labels == 0:
        return [], float(area_px * pixel_size**2)

    dist = ndimage.distance_transform_edt(mask) * pixel_size
    labels_on_branches = labeled[branches]
    # Minimum EDT value per branch label (label indices are 1..n_labels).
    min_dist = ndimage.minimum(dist, labels=labeled, index=np.arange(1, n_labels + 1))
    counts = np.bincount(labels_on_branches, minlength=n_labels + 1)[1:]

    segments = []
    min_width_floor = max(pixel_size, 1e-6)
    for cnt, d_min in zip(counts, min_dist):
        # Ignore 1-2 px rasterization spurs on the discrete skeleton.
        if cnt <= 2 or not np.isfinite(d_min):
            continue
        length = float(cnt) * pixel_size
        width = max(2.0 * float(d_min), min_width_floor)
        segments.append((length, width))
    return segments, float(area_px * pixel_size**2)


def compute_tbc(
    workspace: np.ndarray,
    pixel_size: float = 1.0,
    s_tbc: float = 1.0,
    eps_a: float = 1e-6,
) -> float:
    """TBC(W) = s_TBC / sqrt(Area(W) + eps_a) * sum_i L_i^2 / w_i  (Eq. 1)."""
    segments, area = skeleton_segment_features(workspace, pixel_size=pixel_size)
    if not segments:
        return 0.0
    total = sum((length ** 2) / width for length, width in segments)
    return float(s_tbc * total / np.sqrt(area + eps_a))


def compute_shc(
    flow_sequence: np.ndarray,
    workspace: Optional[np.ndarray] = None,
    pixel_size: float = 1.0,
) -> float:
    """SHC(omega) over a fixed horizon H_omega (Eq. 2).

    Parameters
    ----------
    flow_sequence : np.ndarray, shape (H_omega, H, W, 2)
        Time-varying flow field; [..., 0] = u (x-velocity), [..., 1] = v (y-velocity).
    workspace : np.ndarray, optional
        Binary free-space mask. If given, averages and maxima are taken over free cells.
    pixel_size : float
        Grid spacing for finite-difference vorticity zeta = dv/dx - du/dy.
    """
    flow = np.asarray(flow_sequence, dtype=np.float64)
    if flow.ndim != 4 or flow.shape[-1] != 2:
        raise ValueError(f"flow_sequence must have shape (H_omega, H, W, 2), got {flow.shape}")
    h_omega = flow.shape[0]
    if h_omega == 0:
        return 0.0

    u = flow[..., 0]
    v = flow[..., 1]
    # np.gradient returns derivatives along axis 0 (y) then axis 1 (x).
    du_dy, du_dx = np.gradient(u, pixel_size, axis=(1, 2))
    dv_dy, dv_dx = np.gradient(v, pixel_size, axis=(1, 2))
    vorticity = dv_dx - du_dy
    speed = np.sqrt(u * u + v * v)

    if workspace is not None:
        mask = np.asarray(workspace, dtype=bool)
        if not mask.any():
            return 0.0
        speed_free = speed[:, mask]
        max_speed = speed_free.max(axis=1, keepdims=True)
        normalized_speed = speed_free / np.maximum(max_speed, 1e-12)
        weighted = np.abs(vorticity[:, mask]) * normalized_speed
        return float(weighted.sum() / (h_omega * int(mask.sum())))

    max_speed = speed.max(axis=(1, 2), keepdims=True)
    normalized_speed = speed / np.maximum(max_speed, 1e-12)
    weighted = np.abs(vorticity) * normalized_speed
    n_cells = flow.shape[1] * flow.shape[2]
    return float(weighted.sum() / (h_omega * n_cells))


@dataclass
class ComplexityNormalizer:
    """Min-to-percentile linear scaling of raw TBC/SHC into [0, max_level] (paper: [0, 8])."""

    tbc_raw_min: float = 0.0
    tbc_raw_max: float = 20.0
    shc_raw_min: float = 0.0
    shc_raw_max: float = 0.05
    max_level: float = 8.0

    @classmethod
    def fit(
        cls,
        tbc_values: Iterable[float],
        shc_values: Iterable[float],
        max_level: float = 8.0,
        percentile: float = 98.0,
    ) -> "ComplexityNormalizer":
        tbc = np.asarray(list(tbc_values), dtype=np.float64)
        shc = np.asarray(list(shc_values), dtype=np.float64)
        tbc_pos = tbc[tbc > 0]
        shc_pos = shc[shc > 0]
        t_min = float(tbc_pos.min()) if tbc_pos.size else 0.0
        s_min = float(shc_pos.min()) if shc_pos.size else 0.0
        t_max = float(np.percentile(tbc_pos, percentile)) if tbc_pos.size else 20.0
        s_max = float(np.percentile(shc_pos, percentile)) if shc_pos.size else 0.05
        return cls(
            tbc_raw_min=t_min,
            tbc_raw_max=max(t_max, t_min + 1e-6),
            shc_raw_min=s_min,
            shc_raw_max=max(s_max, s_min + 1e-8),
            max_level=max_level,
        )

    def normalize_tbc(self, raw: float) -> float:
        scaled = (raw - self.tbc_raw_min) / max(self.tbc_raw_max - self.tbc_raw_min, 1e-6)
        return float(np.clip(scaled * self.max_level, 0.0, self.max_level))

    def normalize_shc(self, raw: float) -> float:
        scaled = (raw - self.shc_raw_min) / max(self.shc_raw_max - self.shc_raw_min, 1e-8)
        return float(np.clip(scaled * self.max_level, 0.0, self.max_level))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ComplexityNormalizer":
        return cls(**data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ComplexityNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
