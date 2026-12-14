from dataclasses import dataclass
from math import atan, exp, isfinite

import cv2
import numpy as np


MIN_EDGE_PX = 8.0
MAX_REPROJECTION_RMS_PX = 2.5
FULL_SIZE_SCORE_PX = 60.0
REPROJECTION_SCORE_SCALE_PX = 1.0


@dataclass(frozen=True)
class TargetObservation:
    timestamp_s: float
    detected: bool = False
    heading_error_rad: float | None = None
    distance_m: float | None = None
    confidence: float = 0.0


@dataclass(frozen=True)
class TagPose:
    rvec: np.ndarray
    tvec_m: np.ndarray
    reprojection_rms_px: float


def estimate_tag_pose(
    corners: np.ndarray,
    tag_size_m: float,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
) -> TagPose | None:
    """Estimate pose from four decoded-order corners in the original image."""
    if not isfinite(tag_size_m) or tag_size_m <= 0:
        raise ValueError("Tag side length must be positive and measured in metres")

    image_points = np.asarray(corners, dtype=np.float64)
    if image_points.size != 8 or not np.isfinite(image_points).all():
        return None
    image_points = image_points.reshape(4, 2)

    half = tag_size_m / 2
    # IPPE_SQUARE expects these object points in this exact order.
    object_points = np.array([
        [-half, half, 0],
        [half, half, 0],
        [half, -half, 0],
        [-half, -half, 0],
    ])
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            object_points, image_points, camera_matrix, distortion,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
    except cv2.error:
        return None

    best = None
    for rvec, tvec in zip(rvecs, tvecs):
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        camera_points = object_points @ rotation.T + tvec.ravel()
        if np.any(camera_points[:, 2] <= 0):
            continue

        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, camera_matrix, distortion
        )
        residuals = projected.reshape(4, 2) - image_points
        rms = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
        if isfinite(rms) and (best is None or rms < best.reprojection_rms_px):
            best = TagPose(rvec, tvec.ravel(), rms)
    return best


def measure_target(
    timestamp_s: float,
    corners: np.ndarray | None,
    tag_size_m: float,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    previous: TargetObservation | None = None,
) -> TargetObservation:
    """Measure a decoded target, optionally comparing it to the preceding frame."""
    missing = TargetObservation(timestamp_s)
    if corners is None:
        return missing

    points = np.asarray(corners, dtype=np.float64)
    if points.size != 8 or not np.isfinite(points).all():
        return missing
    points = points.reshape(4, 2)
    if not cv2.isContourConvex(points.astype(np.float32)):
        return missing
    edges = np.roll(points, -1, axis=0) - points
    shortest_edge = float(np.linalg.norm(edges, axis=1).min())
    if shortest_edge < MIN_EDGE_PX:
        return missing

    pose = estimate_tag_pose(points, tag_size_m, camera_matrix, distortion)
    if pose is None or pose.reprojection_rms_px > MAX_REPROJECTION_RMS_PX:
        return missing

    # In the undistorted image, the projected square center lies where the diagonals meet.
    normalized = cv2.undistortPoints(points.reshape(4, 1, 2), camera_matrix, distortion)
    homogeneous = np.column_stack((normalized.reshape(4, 2), np.ones(4)))
    diagonal_a = np.cross(homogeneous[0], homogeneous[2])
    diagonal_b = np.cross(homogeneous[1], homogeneous[3])
    center = np.cross(diagonal_a, diagonal_b)
    if not np.isfinite(center).all() or abs(center[2]) < 1e-12:
        return missing
    heading = atan(center[0] / center[2])
    distance = float(pose.tvec_m[2])

    size_score = min(shortest_edge / FULL_SIZE_SCORE_PX, 1.0)
    fit_score = exp(-0.5 * (pose.reprojection_rms_px / REPROJECTION_SCORE_SCALE_PX)**2)
    confidence = size_score * fit_score
    if previous is not None and previous.detected:
        # Abrupt changes in adjacent frames lower quality without dropping a valid pose.
        heading_change = abs(heading - previous.heading_error_rad)
        relative_depth_change = abs(distance - previous.distance_m) / previous.distance_m
        change = max(heading_change / 0.12, relative_depth_change / 0.20)
        confidence *= 1.0 - 0.25 * min(change, 1.0)

    return TargetObservation(timestamp_s, True, heading, distance, confidence)
