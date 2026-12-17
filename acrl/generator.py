"""Procedural CCPP instance generation with Perlin noise and band rejection sampling.

Follows Appendix E.1 of the paper:
  1. Multi-octave Perlin workspace masks refined by morphological operations,
     accepted when TBC(W) lies in the target region band.
  2. Time-varying 3D Perlin flow fields with randomized amplitude, spatial
     frequency, and temporal frequency, accepted when SHC(omega) lies in the
     target region band over a fixed horizon H_omega.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perlin_2d(
    rng: np.random.Generator,
    height: int,
    width: int,
    base_freq: float = 1.0 / 32.0,
    octaves: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    phase: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Vectorized multi-octave gradient Perlin noise in [0, 1] with random phase offset."""
    out = np.zeros((height, width), dtype=np.float64)
    amp = 1.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64) * base_freq
    if phase is not None:
        yy += phase[0]
        xx += phase[1]
    for _ in range(octaves):
        gh = int(np.floor(yy.max())) + 2
        gw = int(np.floor(xx.max())) + 2
        angles = rng.uniform(0.0, 2.0 * np.pi, size=(gh, gw))
        gx, gy = np.cos(angles), np.sin(angles)
        x0 = np.floor(xx).astype(np.int64)
        y0 = np.floor(yy).astype(np.int64)
        xf = xx - x0
        yf = yy - y0
        u, v = _fade(xf), _fade(yf)
        n00 = gx[y0, x0] * xf + gy[y0, x0] * yf
        n10 = gx[y0, x0 + 1] * (xf - 1.0) + gy[y0, x0 + 1] * yf
        n01 = gx[y0 + 1, x0] * xf + gy[y0 + 1, x0] * (yf - 1.0)
        n11 = gx[y0 + 1, x0 + 1] * (xf - 1.0) + gy[y0 + 1, x0 + 1] * (yf - 1.0)
        nx0 = n00 + u * (n10 - n00)
        nx1 = n01 + u * (n11 - n01)
        out += amp * (nx0 + v * (nx1 - nx0))
        amp *= persistence
        xx *= lacunarity
        yy *= lacunarity
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-12)


def perlin_3d(
    rng: np.random.Generator,
    n_time: int,
    height: int,
    width: int,
    freq_xy: float = 1.0 / 32.0,
    freq_t: float = 0.08,
    octaves: int = 3,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    phase: Optional[Tuple[float, float, float]] = None,
) -> np.ndarray:
    """Vectorized 3D gradient Perlin noise for spatiotemporal flow generation.

    `phase` = (phase_t, phase_y, phase_x) shifts the sampling window in space-time,
    providing diverse flow realizations even at identical frequencies and amplitudes.
    """
    out = np.zeros((n_time, height, width), dtype=np.float64)
    amp = 1.0
    tt, yy, xx = np.mgrid[0:n_time, 0:height, 0:width].astype(np.float64)
    tt *= freq_t
    yy *= freq_xy
    xx *= freq_xy
    if phase is not None:
        tt += phase[0]
        yy += phase[1]
        xx += phase[2]
    for _ in range(octaves):
        gt = int(np.floor(tt.max())) + 2
        gh = int(np.floor(yy.max())) + 2
        gw = int(np.floor(xx.max())) + 2
        angles = rng.uniform(0.0, 2.0 * np.pi, size=(gt, gh, gw))
        z_ang = rng.uniform(-1.0, 1.0, size=(gt, gh, gw))
        planar = np.sqrt(1.0 - z_ang * z_ang)
        gx = np.cos(angles) * planar
        gy = np.sin(angles) * planar
        gt0 = np.floor(tt).astype(np.int64)
        y0 = np.floor(yy).astype(np.int64)
        x0 = np.floor(xx).astype(np.int64)
        tf = tt - gt0
        yf = yy - y0
        xf = xx - x0
        wt, wy, wx = _fade(tf), _fade(yf), _fade(xf)

        def dot(dt: int, dy: int, dx: int) -> np.ndarray:
            return (
                gx[gt0 + dt, y0 + dy, x0 + dx] * (xf - dx)
                + gy[gt0 + dt, y0 + dy, x0 + dx] * (yf - dy)
                + z_ang[gt0 + dt, y0 + dy, x0 + dx] * (tf - dt)
            )

        n000, n100 = dot(0, 0, 0), dot(0, 0, 1)
        n010, n110 = dot(0, 1, 0), dot(0, 1, 1)
        n001, n101 = dot(1, 0, 0), dot(1, 0, 1)
        n011, n111 = dot(1, 1, 0), dot(1, 1, 1)
        n00 = n000 + wx * (n100 - n000)
        n10 = n010 + wx * (n110 - n010)
        n01 = n001 + wx * (n101 - n001)
        n11 = n011 + wx * (n111 - n011)
        ny0 = n00 + wy * (n10 - n00)
        ny1 = n01 + wy * (n11 - n01)
        out += amp * (ny0 + wt * (ny1 - ny0))
        amp *= persistence
        tt *= lacunarity
        yy *= lacunarity
        xx *= lacunarity
    lo, hi = float(out.min()), float(out.max())
    return (out - lo) / max(hi - lo, 1e-12)


@dataclass
class CCPPInstance:
    """A generated CCPP context c = (W, omega) with complexity coordinate xi(c)."""

    workspace: np.ndarray          # bool (H, W), True = navigable free space
    flow: np.ndarray               # float32 (H_omega, H, W, 2), [..., 0]=u, [..., 1]=v
    tbc_raw: float
    shc_raw: float
    tbc: float                     # normalized to [0, 8]
    shc: float                     # normalized to [0, 8]
    start_row: int
    start_col: int
    start_heading: float
    meta: Optional[dict] = None    # generation trace (morph ops, errors, flow phase/amp)

    @property
    def size(self) -> int:
        return int(self.workspace.shape[0])


def _band_midpoint(band: Tuple[float, float]) -> float:
    return 0.5 * (float(band[0]) + float(band[1]))


class CCPPInstanceGenerator:
    """Joint rejection-sampling generator for target complexity (TBC*, SHC*).

    Geometry matching: multi-octave Perlin base shape -> iterative opening
    (erosion followed by dilation, creating narrow passages to raise TBC) or
    closing (dilation followed by erosion, connecting regions to lower TBC)
    until TBC(W) matches the target within `tol` (default 10%) or the target band.

    Dynamics matching: after fixing W, 3D Perlin (space + time) noise with random
    phase offsets is generated; spatial frequency controls vorticity density and
    amplitude scales SHC linearly to match SHC* within `tol` or the target band.
    """

    def __init__(
        self,
        size: int = 128,
        h_omega: int = 16,
        pixel_size: float = 1.0,
        coverage_radius_px: float = 4.0,
        normalizer: Optional["ComplexityNormalizer"] = None,
        calibrate_samples: int = 160,
        calibrate_seed: int = 12345,
        min_free_ratio: float = 0.22,
    ):
        from .complexity import ComplexityNormalizer, compute_shc, compute_tbc

        self.size = int(size)
        self.h_omega = int(h_omega)
        self.pixel_size = float(pixel_size)
        self.coverage_radius_px = float(coverage_radius_px)
        self.min_free_ratio = float(min_free_ratio)
        self._tbc_fn = compute_tbc
        self._shc_fn = compute_shc

        if normalizer is None:
            cal_rng = np.random.default_rng(calibrate_seed)
            tbc_vals, shc_vals = [], []
            for _ in range(calibrate_samples):
                ws = self.generate_workspace(cal_rng)
                fl = self.generate_flow(cal_rng, ws)
                tbc_vals.append(self._tbc_fn(ws, pixel_size=self.pixel_size))
                shc_vals.append(self._shc_fn(fl, workspace=ws, pixel_size=self.pixel_size))
            self.normalizer = ComplexityNormalizer.fit(tbc_vals, shc_vals)
        else:
            self.normalizer = normalizer

    # ------------------------------------------------------- geometry construction
    def _clean_mask(self, mask: np.ndarray) -> Optional[np.ndarray]:
        """Fill pinholes, keep largest connected component, and check navigability."""
        mask = np.asarray(mask, dtype=bool).copy()
        holes = ~mask
        lbl, n = ndimage.label(holes)
        if n > 1:
            border_labels = set(np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]])))
            for lab in range(1, n + 1):
                if lab not in border_labels and (lbl == lab).sum() < 12:
                    mask[lbl == lab] = True
        lbl, n = ndimage.label(mask)
        if n == 0:
            return None
        if n > 1:
            counts = np.bincount(lbl.ravel())
            counts[0] = 0
            mask = lbl == int(np.argmax(counts))
        mask[[0, 1, -2, -1], :] = False
        mask[:, [0, 1, -2, -1]] = False
        if mask.mean() < self.min_free_ratio:
            return None
        return mask

    def generate_base_workspace(self, rng: np.random.Generator, target_tbc: Optional[float] = None) -> np.ndarray:
        """Random multi-octave Perlin base shape (random seed, frequency, and phase).

        Lower spatial frequencies yield smoother, elongated basins (lower TBC);
        higher frequencies yield richer branching boundaries (higher TBC).
        """
        octaves = 4
        if target_tbc is None:
            base_freq = rng.uniform(1.0 / 56.0, 1.0 / 26.0)
        elif target_tbc < 2.0:
            base_freq = rng.uniform(1.0 / 96.0, 1.0 / 60.0)
            octaves = 3
        elif target_tbc < 5.0:
            base_freq = rng.uniform(1.0 / 56.0, 1.0 / 32.0)
        else:
            base_freq = rng.uniform(1.0 / 40.0, 1.0 / 22.0)
        phase = (rng.uniform(0, 64), rng.uniform(0, 64))
        field = perlin_2d(rng, self.size, self.size, base_freq=base_freq, octaves=octaves, phase=phase)
        quantile = rng.uniform(0.40, 0.55)
        mask = self._clean_mask(field > np.quantile(field, quantile))
        if mask is None:
            return field > np.quantile(field, 0.42)
        return mask

    @staticmethod
    def _apply_morphology(mask: np.ndarray, op: str, radius: int, square: bool = False) -> np.ndarray:
        """Opening (erosion->dilation) raises TBC; closing (dilation->erosion) lowers TBC."""
        struct = np.ones((3, 3), dtype=bool) if square else ndimage.generate_binary_structure(2, 1)
        if op == "open":
            return ndimage.binary_opening(mask, structure=struct, iterations=radius)
        if op == "close":
            return ndimage.binary_closing(mask, structure=struct, iterations=radius)
        if op == "dilate":
            return ndimage.binary_dilation(mask, structure=struct, iterations=radius)
        if op == "erode":
            return ndimage.binary_erosion(mask, structure=struct, iterations=radius)
        raise ValueError(f"Unknown morphology op: {op}")

    def _add_obstacle_islands(self, mask: np.ndarray, rng: np.random.Generator, n_islands: int = 3) -> np.ndarray:
        """Seed small interior obstacles to split open basins into narrow branching channels."""
        out = mask.copy()
        radius = int(rng.integers(2, 5))
        edt = ndimage.distance_transform_edt(out)
        candidates = np.argwhere(edt > radius + 2.5)
        if len(candidates) == 0:
            return out
        yy, xx = np.mgrid[0 : self.size, 0 : self.size]
        for idx in rng.choice(len(candidates), size=min(n_islands, len(candidates)), replace=False):
            r, c = candidates[int(idx)]
            out |= (yy - r) ** 2 + (xx - c) ** 2 <= radius**2
        return out

    def match_workspace(
        self,
        rng: np.random.Generator,
        tbc_band: Tuple[float, float] = (0.0, 8.0),
        tol: float = 0.10,
        max_steps: int = 10,
    ) -> Tuple[np.ndarray, dict]:
        """Iteratively adjust morphology until TBC(W) hits the band / 10% target error."""
        t_lo, t_hi = float(tbc_band[0]), float(tbc_band[1])
        t_target = _band_midpoint(tbc_band)
        ws = self.generate_base_workspace(rng, target_tbc=t_target)

        def _tbc_val(m: np.ndarray) -> float:
            return self.normalizer.normalize_tbc(self._tbc_fn(m, pixel_size=self.pixel_size))

        def _error(val: float) -> float:
            if t_lo <= val <= t_hi:
                return 0.0
            rel = abs(val - t_target) / max(t_target, 1e-3)
            return min(abs(val - t_lo), abs(val - t_hi)) / max(t_hi - t_lo, 1.0) + 0.05 * rel

        def _accepted(val: float) -> bool:
            rel_ok = abs(val - t_target) / max(t_target, 1e-3) <= tol if t_target > 0 else val <= tol
            return (t_lo <= val <= t_hi) or rel_ok

        best_ws, best_val = ws, _tbc_val(ws)
        best_score = _error(best_val)
        morph_ops = []
        for _ in range(max_steps):
            if _accepted(best_val):
                break
            # Primary rule: opening (erosion->dilation) to raise TBC, closing (dilation->erosion) to lower TBC.
            primary_op = "open" if best_val < t_target else "close"
            alt_op = "close" if primary_op == "open" else "open"
            radii = [2, 3, 4] if (primary_op == "close" and best_val - t_target > 2.0) else [1, 2, 3]
            rng.shuffle(radii)
            improved = False
            for op in (primary_op, alt_op):
                radius = radii[0] if op == primary_op else 1
                square = bool(rng.integers(0, 2))
                cand = self._clean_mask(self._apply_morphology(best_ws, op, radius, square=square))
                if cand is None:
                    continue
                cand_val = _tbc_val(cand)
                if _accepted(cand_val):
                    best_ws, best_val = cand, cand_val
                    morph_ops.append(f"{op}{radius}")
                    improved = True
                    break
                cand_score = _error(cand_val)
                if cand_score < best_score:
                    best_ws, best_val, best_score = cand, cand_val, cand_score
                    morph_ops.append(f"{op}{radius}")
                    improved = True
                    break
            if not improved:
                # Explore remaining radii of the primary operation before falling back to a new base.
                for radius in radii[1:]:
                    cand = self._clean_mask(self._apply_morphology(best_ws, primary_op, radius, square=False))
                    if cand is None:
                        continue
                    cand_val = _tbc_val(cand)
                    if _error(cand_val) < best_score:
                        best_ws, best_val, best_score = cand, cand_val, _error(cand_val)
                        morph_ops.append(f"{primary_op}{radius}")
                        improved = True
                        break
            if not improved and primary_op == "open":
                cand = self._clean_mask(self._add_obstacle_islands(best_ws, rng, n_islands=int(rng.integers(2, 5))))
                if cand is not None:
                    cand_val = _tbc_val(cand)
                    if _error(cand_val) < best_score:
                        best_ws, best_val, best_score = cand, cand_val, _error(cand_val)
                        morph_ops.append("open_islands")
                        improved = True
            if not improved:
                # Resample a fresh Perlin base boundary (joint rejection over geometry seeds).
                fresh = self.generate_base_workspace(rng, target_tbc=t_target)
                fresh_val = _tbc_val(fresh)
                if _error(fresh_val) < best_score:
                    best_ws, best_val, best_score = fresh, fresh_val, _error(fresh_val)
                    morph_ops.append("resample")
        meta = {
            "morph_ops": morph_ops,
            "morph_steps": len(morph_ops),
            "tbc_target": t_target,
            "tbc_rel_err": abs(best_val - t_target) / max(t_target, 1e-3),
            "free_ratio": float(best_ws.mean()),
        }
        return best_ws, meta

    def generate_workspace(self, rng: np.random.Generator) -> np.ndarray:
        """Sample a connected Perlin workspace with random morphological refinement."""
        if not hasattr(self, "normalizer"):
            mask = self.generate_base_workspace(rng)
            for _ in range(int(rng.integers(1, 3))):
                op = str(rng.choice(["open", "close", "dilate"]))
                cand = self._clean_mask(self._apply_morphology(mask, op, int(rng.integers(1, 3))))
                if cand is not None:
                    mask = cand
            return mask
        ws, _ = self.match_workspace(rng, tbc_band=(0.0, 8.0), max_steps=2)
        return ws

    # ------------------------------------------------------- dynamics construction
    def match_flow(
        self,
        rng: np.random.Generator,
        workspace: np.ndarray,
        shc_band: Tuple[float, float] = (0.0, 8.0),
        tol: float = 0.10,
        max_tries: int = 12,
    ) -> Tuple[np.ndarray, dict]:
        """Match SHC(omega) via 3D Perlin spatial frequency, random phase, and amplitude."""
        s_lo, s_hi = float(shc_band[0]), float(shc_band[1])
        s_target = _band_midpoint(shc_band)

        def _accepted(val: float) -> bool:
            rel_ok = abs(val - s_target) / max(s_target, 1e-3) <= tol if s_target > 0 else val <= tol
            return (s_lo <= val <= s_hi) or rel_ok

        def _error(val: float) -> float:
            if s_lo <= val <= s_hi:
                return 0.0
            rel = abs(val - s_target) / max(s_target, 1e-3)
            return min(abs(val - s_lo), abs(val - s_hi)) / max(s_hi - s_lo, 1.0) + 0.05 * rel

        best_flow, best_val, best_score, best_info = None, 0.0, float("inf"), {}
        for _ in range(max_tries):
            freq_xy = rng.uniform(1.0 / 56.0, 1.0 / 12.0)
            freq_t = rng.uniform(0.02, 0.22)
            octaves = int(rng.integers(2, 5))
            # Random space-time phase offset ensures diverse flow realizations.
            phase = (rng.uniform(0, 32), rng.uniform(0, 64), rng.uniform(0, 64))
            u0 = (perlin_3d(rng, self.h_omega, self.size, self.size, freq_xy, freq_t, octaves, phase=phase) - 0.5) * 2.0
            v0 = (perlin_3d(rng, self.h_omega, self.size, self.size, freq_xy * rng.uniform(0.7, 1.4), freq_t * rng.uniform(0.7, 1.4), octaves, phase=(phase[0] + 13.7, phase[1] + 7.1, phase[2] + 19.3)) - 0.5) * 2.0
            unit_flow = np.stack([u0, v0], axis=-1).astype(np.float32) * workspace[None, ..., None]
            s_unit = self._shc_fn(unit_flow, workspace=workspace, pixel_size=self.pixel_size)

            if s_target > 0 and s_unit > 1e-9:
                # SHC(A * omega) = A * SHC(omega) for A > 0: solve amplitude directly.
                raw_target = self.normalizer.shc_raw_min + (s_target / self.normalizer.max_level) * (self.normalizer.shc_raw_max - self.normalizer.shc_raw_min)
                amplitude = float(np.clip(raw_target / s_unit, 0.2, 14.0))
            else:
                amplitude = float(rng.uniform(0.4, 7.5))

            flow = unit_flow * amplitude
            s_raw = self._shc_fn(flow, workspace=workspace, pixel_size=self.pixel_size)
            s_val = self.normalizer.normalize_shc(s_raw)
            if _accepted(s_val):
                best_flow, best_val = flow, s_val
                best_info = {"flow_phase": phase, "flow_freq_xy": freq_xy, "flow_freq_t": freq_t, "flow_amp": amplitude}
                break
            score = _error(s_val)
            if score < best_score:
                best_flow, best_val, best_score = flow, s_val, score
                best_info = {"flow_phase": phase, "flow_freq_xy": freq_xy, "flow_freq_t": freq_t, "flow_amp": amplitude}

        best_info["shc_target"] = s_target
        best_info["shc_rel_err"] = abs(best_val - s_target) / max(s_target, 1e-3)
        return best_flow, best_info

    def generate_flow(self, rng: np.random.Generator, workspace: np.ndarray) -> np.ndarray:
        """Sample a random time-varying spatiotemporal Perlin flow field."""
        if not hasattr(self, "normalizer"):
            freq_xy = rng.uniform(1.0 / 56.0, 1.0 / 12.0)
            freq_t = rng.uniform(0.02, 0.22)
            amp = rng.uniform(0.4, 7.5)
            phase = (rng.uniform(0, 32), rng.uniform(0, 64), rng.uniform(0, 64))
            u = (perlin_3d(rng, self.h_omega, self.size, self.size, freq_xy, freq_t, 3, phase=phase) - 0.5) * 2.0 * amp
            v = (perlin_3d(rng, self.h_omega, self.size, self.size, freq_xy * 0.85, freq_t * 0.85, 3, phase=(phase[0] + 13.7, phase[1] + 7.1, phase[2] + 19.3)) - 0.5) * 2.0 * amp
            return np.stack([u, v], axis=-1).astype(np.float32) * workspace[None, ..., None]
        flow, _ = self.match_flow(rng, workspace, shc_band=(0.0, 8.0), max_tries=1)
        return flow

    def _random_start(self, rng: np.random.Generator, workspace: np.ndarray) -> Tuple[int, int, float]:
        dist = ndimage.distance_transform_edt(workspace)
        feasible = np.argwhere(dist >= max(self.coverage_radius_px + 1.0, 3.0))
        if feasible.size == 0:
            feasible = np.argwhere(workspace)
        row, col = feasible[int(rng.integers(0, len(feasible)))]
        return int(row), int(col), float(rng.uniform(0.0, 2.0 * np.pi))

    def sample(
        self,
        tbc_band: Tuple[float, float] = (0.0, 1.0),
        shc_band: Tuple[float, float] = (0.0, 1.0),
        rng: Optional[np.random.Generator] = None,
        tol: float = 0.10,
        max_geom_tries: int = 10,
        max_flow_tries: int = 12,
    ) -> CCPPInstance:
        """Jointly construct an instance with TBC(W) and SHC(omega) in the target bands."""
        rng = rng or np.random.default_rng()
        workspace, t_meta = self.match_workspace(rng, tbc_band=tbc_band, tol=tol, max_steps=max_geom_tries)
        flow, s_meta = self.match_flow(rng, workspace, shc_band=shc_band, tol=tol, max_tries=max_flow_tries)
        row, col, heading = self._random_start(rng, workspace)
        t_raw = float(self._tbc_fn(workspace, pixel_size=self.pixel_size))
        s_raw = float(self._shc_fn(flow, workspace=workspace, pixel_size=self.pixel_size))
        return CCPPInstance(
            workspace=workspace,
            flow=flow,
            tbc_raw=t_raw,
            shc_raw=s_raw,
            tbc=float(self.normalizer.normalize_tbc(t_raw)),
            shc=float(self.normalizer.normalize_shc(s_raw)),
            start_row=row,
            start_col=col,
            start_heading=heading,
            meta={**t_meta, **s_meta},
        )

    def sample_target(
        self,
        tbc_target: float,
        shc_target: float,
        rng: Optional[np.random.Generator] = None,
        tol: float = 0.10,
    ) -> CCPPInstance:
        """Point-target API: construct an instance matching (TBC*, SHC*) within `tol`."""
        t_target = float(np.clip(tbc_target, 0.0, self.normalizer.max_level))
        s_target = float(np.clip(shc_target, 0.0, self.normalizer.max_level))
        half_t = max(0.05, 0.15 * t_target)
        half_s = max(0.05, 0.15 * s_target)
        return self.sample(
            tbc_band=(max(0.0, t_target - half_t), min(self.normalizer.max_level, t_target + half_t)),
            shc_band=(max(0.0, s_target - half_s), min(self.normalizer.max_level, s_target + half_s)),
            rng=rng,
            tol=tol,
        )


def pairwise_iou(instances: list) -> float:
    """Mean pairwise intersection-over-union of workspace masks (1.0 = identical)."""
    if len(instances) < 2:
        return 1.0
    masks = [inst.workspace for inst in instances]
    ious = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            inter = np.logical_and(masks[i], masks[j]).sum()
            union = np.logical_or(masks[i], masks[j]).sum()
            ious.append(float(inter) / max(float(union), 1.0))
    return float(np.mean(ious))


def stage_band(stage_idx: int, n_stages: int = 8, max_level: float = 8.0) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return (TBC band, SHC band) for 0-indexed diagonal stage n in [n, n+1] x [n, n+1]."""
    lo = stage_idx * (max_level / n_stages)
    hi = (stage_idx + 1) * (max_level / n_stages)
    return (lo, hi), (lo, hi)
