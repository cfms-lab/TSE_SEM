"""Ground-truth measurements for Bezier fiber detections on synthetic phantoms."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2 as cv
import numpy as np

from cfmsMetaball.phantom_fibers import _bezier2


@dataclass(frozen=True, slots=True)
class GroundTruthFiber:
    fiber_id: int
    points: np.ndarray
    radius: float
    z: float
    layer: int
    angle_deg: float
    visible_fraction: float


@dataclass(frozen=True, slots=True)
class GroundTruthMetrics:
    n_gt: int
    n_detected: int
    centerline_recall: float
    centerline_precision: float
    centerline_f1: float
    visible_recall: float
    occluded_recall: float
    angle_mae_deg: float
    radius_mae_px: float
    depth_spearman: float | None
    true_layers: int
    predicted_layers: int
    layer_score: float
    count_score: float
    ground_truth_score: float

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def load_phantom_ground_truth(image_path: str | Path) -> list[GroundTruthFiber]:
    csv_path = Path(image_path).with_name(Path(image_path).stem + "_gt.csv")
    fibers: list[GroundTruthFiber] = []
    with csv_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            p0 = np.array([float(row["P0x"]), float(row["P0y"])])
            p1 = np.array([float(row["P1x"]), float(row["P1y"])])
            p2 = np.array([float(row["P2x"]), float(row["P2y"])])
            fibers.append(GroundTruthFiber(
                fiber_id=int(row["id"]),
                points=_bezier2(p0, p1, p2, 160),
                radius=float(row["r"]),
                z=float(row["z"]),
                layer=int(row.get("layer", 0)),
                angle_deg=float(row["angle_deg"]),
                visible_fraction=float(row["visible_frac"]),
            ))
    return fibers


def _axial_difference(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    difference = np.abs(first - second) % 180.0
    return np.minimum(difference, 180.0 - difference)


def _samples(points: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    sampled = np.asarray(points, dtype=float)[::step]
    if len(sampled) < 2:
        sampled = np.asarray(points, dtype=float)
    tangent = np.gradient(sampled, axis=0)
    angles = np.degrees(np.arctan2(tangent[:, 1], tangent[:, 0])) % 180.0
    return sampled, angles


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def _spearman(first: Iterable[float], second: Iterable[float]) -> float | None:
    a = np.asarray(list(first), dtype=float)
    b = np.asarray(list(second), dtype=float)
    if len(a) < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    ra, rb = _average_ranks(a), _average_ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def _visibility_label(
    ground_truth: list[GroundTruthFiber], shape: tuple[int, int]
) -> np.ndarray:
    label = np.full(shape, -1, dtype=np.int32)
    for fiber in sorted(ground_truth, key=lambda item: item.z):
        mask = np.zeros(shape, dtype=np.uint8)
        polyline = np.round(fiber.points).astype(np.int32).reshape(-1, 1, 2)
        cv.polylines(
            mask, [polyline], False, 1,
            thickness=max(int(round(2.0 * fiber.radius)), 2),
        )
        label[mask > 0] = fiber.fiber_id
    return label


def _detected_record(fiber: Any) -> dict[str, Any]:
    return {
        "points": np.asarray(fiber.P, dtype=float),
        "radius": 0.5 * (float(fiber.r0) + float(fiber.r1)),
        "z": float(getattr(fiber, "z", getattr(fiber, "bright", 0.0))),
    }


def evaluate_ground_truth(
    detected_fibers: Iterable[Any],
    ground_truth: list[GroundTruthFiber],
    image_shape: tuple[int, int],
    *,
    predicted_layers: int,
    minimum_visible_fraction: float = 0.20,
) -> GroundTruthMetrics:
    """Measure full and genuinely occluded centerline recovery.

    Matching is coverage based and permits several detected fragments to map to
    one true fiber.  Samples outside the image are excluded, unlike the legacy
    validation script, so border-crossing phantom curves do not depress recall.
    """
    height, width = int(image_shape[0]), int(image_shape[1])
    all_truth = list(ground_truth)
    truth = [fiber for fiber in all_truth if fiber.visible_fraction >= minimum_visible_fraction]
    detected = [_detected_record(fiber) for fiber in detected_fibers]
    true_layers = len({fiber.layer for fiber in truth}) if truth else 0
    if not truth or not detected:
        return GroundTruthMetrics(
            n_gt=len(truth), n_detected=len(detected),
            centerline_recall=0.0, centerline_precision=0.0, centerline_f1=0.0,
            visible_recall=0.0, occluded_recall=0.0,
            angle_mae_deg=180.0, radius_mae_px=float("inf"), depth_spearman=None,
            true_layers=true_layers, predicted_layers=predicted_layers,
            layer_score=0.0, count_score=0.0, ground_truth_score=0.0,
        )

    label = _visibility_label(all_truth, (height, width))
    true_points: list[np.ndarray] = []
    true_angles: list[np.ndarray] = []
    true_indices: list[np.ndarray] = []
    true_radii: list[np.ndarray] = []
    true_visible: list[np.ndarray] = []
    for index, fiber in enumerate(truth):
        points, angles = _samples(fiber.points, 2)
        inside = (
            (points[:, 0] >= 0) & (points[:, 0] < width)
            & (points[:, 1] >= 0) & (points[:, 1] < height)
        )
        points, angles = points[inside], angles[inside]
        if not len(points):
            continue
        x = np.clip(np.rint(points[:, 0]).astype(int), 0, width - 1)
        y = np.clip(np.rint(points[:, 1]).astype(int), 0, height - 1)
        true_points.append(points)
        true_angles.append(angles)
        true_indices.append(np.full(len(points), index, dtype=int))
        true_radii.append(np.full(len(points), fiber.radius, dtype=float))
        true_visible.append(label[y, x] == fiber.fiber_id)

    detected_points: list[np.ndarray] = []
    detected_angles: list[np.ndarray] = []
    detected_indices: list[np.ndarray] = []
    for index, fiber in enumerate(detected):
        points, angles = _samples(fiber["points"], 3)
        inside = (
            (points[:, 0] >= 0) & (points[:, 0] < width)
            & (points[:, 1] >= 0) & (points[:, 1] < height)
        )
        points, angles = points[inside], angles[inside]
        if not len(points):
            continue
        detected_points.append(points)
        detected_angles.append(angles)
        detected_indices.append(np.full(len(points), index, dtype=int))

    if not true_points or not detected_points:
        return evaluate_ground_truth([], truth, image_shape, predicted_layers=predicted_layers)

    gp = np.vstack(true_points)
    ga = np.concatenate(true_angles)
    gi = np.concatenate(true_indices)
    gr = np.concatenate(true_radii)
    gv = np.concatenate(true_visible)
    dp = np.vstack(detected_points)
    da = np.concatenate(detected_angles)
    di = np.concatenate(detected_indices)

    distance = np.hypot(gp[:, 0:1] - dp[None, :, 0], gp[:, 1:2] - dp[None, :, 1])
    angle_difference = _axial_difference(ga[:, None], da[None, :])
    covered = (distance <= np.maximum(3.0, 0.8 * gr)[:, None]) & (angle_difference <= 20.0)
    gt_hit = covered.any(axis=1)
    det_hit = covered.any(axis=0)
    recall = float(gt_hit.mean())
    precision = float(det_hit.mean())
    f1 = 2.0 * recall * precision / max(recall + precision, 1e-12)
    visible_recall = float(gt_hit[gv].mean()) if gv.any() else 1.0
    occluded_recall = float(gt_hit[~gv].mean()) if (~gv).any() else 1.0

    gt_rows, det_columns = np.nonzero(covered)
    coverage = np.zeros((len(truth), len(detected)), dtype=np.int64)
    np.add.at(coverage, (gi[gt_rows], di[det_columns]), 1)
    angle_errors: list[float] = []
    radius_errors: list[float] = []
    mapped_z: list[list[tuple[float, int]]] = [[] for _ in truth]
    for detected_index, fiber in enumerate(detected):
        truth_index = int(np.argmax(coverage[:, detected_index]))
        support = int(coverage[truth_index, detected_index])
        if support < 5:
            continue
        true_fiber = truth[truth_index]
        points = fiber["points"]
        chord = points[-1] - points[0]
        detected_angle = float(np.degrees(np.arctan2(chord[1], chord[0])) % 180.0)
        angle_errors.append(float(_axial_difference(
            np.array(detected_angle), np.array(true_fiber.angle_deg)
        )))
        radius_errors.append(abs(float(fiber["radius"]) - true_fiber.radius))
        mapped_z[truth_index].append((float(fiber["z"]), support))

    true_z: list[float] = []
    predicted_z: list[float] = []
    for index, matches in enumerate(mapped_z):
        if not matches:
            continue
        weights = np.array([support for _z, support in matches], dtype=float)
        values = np.array([z for z, _support in matches], dtype=float)
        true_z.append(truth[index].z)
        predicted_z.append(float(np.average(values, weights=weights)))
    depth_rho = _spearman(predicted_z, true_z)

    layer_score = 1.0 - abs(predicted_layers - true_layers) / max(
        predicted_layers, true_layers, 1
    )
    count_score = 1.0 - min(abs(len(detected) - len(truth)) / max(len(truth), 1), 1.0)
    angle_mae = float(np.mean(angle_errors)) if angle_errors else 180.0
    radius_mae = float(np.mean(radius_errors)) if radius_errors else float("inf")
    radius_reference = float(np.median([fiber.radius for fiber in truth]))
    angle_score = 1.0 - min(angle_mae / 30.0, 1.0)
    radius_score = 1.0 - min(radius_mae / max(radius_reference, 1e-9), 1.0)
    depth_score = 1.0 if true_layers <= 1 else (
        0.0 if depth_rho is None else 0.5 * (depth_rho + 1.0)
    )
    score = (
        0.30 * f1
        + 0.25 * occluded_recall
        + 0.15 * depth_score
        + 0.15 * layer_score
        + 0.05 * angle_score
        + 0.05 * radius_score
        + 0.05 * count_score
    )
    return GroundTruthMetrics(
        n_gt=len(truth), n_detected=len(detected),
        centerline_recall=recall, centerline_precision=precision, centerline_f1=f1,
        visible_recall=visible_recall, occluded_recall=occluded_recall,
        angle_mae_deg=angle_mae, radius_mae_px=radius_mae,
        depth_spearman=depth_rho, true_layers=true_layers,
        predicted_layers=predicted_layers, layer_score=layer_score,
        count_score=count_score, ground_truth_score=float(score),
    )
