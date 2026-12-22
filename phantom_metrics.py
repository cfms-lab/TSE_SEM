"""합성 팬텀의 정답 교차와 요약 통계 — run_phantom_benchmark.py 가 쓰는 보조 함수."""
from __future__ import annotations

import cv2
import numpy as np

PI = np.pi


def axial_diff(a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % 180.0
    return np.minimum(d, 180.0 - d)


def gt_tubes(gt_fibers, shape):
    """섬유별 관(tube) 마스크와, 위층이 아래층을 가린 라벨 지도."""
    masks = {}
    label = np.full(shape, -1, np.int32)
    for f in sorted(gt_fibers, key=lambda f: f.z):
        m = np.zeros(shape, np.uint8)
        pl = np.round(f.points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(m, [pl], False, 1, thickness=max(int(round(2.0 * f.radius)), 2))
        masks[f.fiber_id] = m
        label[m > 0] = f.fiber_id
    return masks, label


def _local_tangent_deg(points):
    t = np.gradient(np.asarray(points, float), axis=0)
    return np.degrees(np.arctan2(t[:, 1], t[:, 0])) % 180.0


def gt_crossings(gt_fibers, masks, shape):
    """정답 섬유 쌍의 교차 — 두 관이 겹치는 영역의 무게중심, 각도 차, 위·아래 섬유."""
    by_id = {f.fiber_id: f for f in gt_fibers}
    tangents = {f.fiber_id: _local_tangent_deg(f.points) for f in gt_fibers}
    out = []
    ids = sorted(masks)
    H, W = shape
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            ov = (masks[i] > 0) & (masks[j] > 0)
            n = int(ov.sum())
            if n == 0:
                continue
            ys, xs = np.nonzero(ov)
            cx, cy = float(xs.mean()), float(ys.mean())
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            fi, fj = by_id[i], by_id[j]
            ki = int(np.argmin(np.hypot(fi.points[:, 0] - cx, fi.points[:, 1] - cy)))
            kj = int(np.argmin(np.hypot(fj.points[:, 0] - cx, fj.points[:, 1] - cy)))
            dang = float(axial_diff(tangents[i][ki], tangents[j][kj]))
            top, bottom = (i, j) if fi.z >= fj.z else (j, i)
            out.append(dict(i=i, j=j, x=cx, y=cy, n_px=n, angle_diff=dang, top=top, bottom=bottom,
                            radius=float(np.sqrt(n / PI)),
                            both_visible=bool(fi.visible_fraction >= 0.2 and fj.visible_fraction >= 0.2)))
    return out


def summarize(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return dict(n=0, mean=np.nan, std=np.nan, min=np.nan, max=np.nan)
    return dict(n=int(len(v)), mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                min=float(v.min()), max=float(v.max()))
