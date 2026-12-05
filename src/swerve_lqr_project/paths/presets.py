"""Geometry for the command-line path presets."""
import numpy as np

from ..config import (
    BEZIER_SAMPLES_PER_SEGMENT, BEZIER_SMOOTHNESS, BEZIER_WAYPOINTS,
    BLUE_STORAGE_WAYPOINTS, CIRCLE_RADIUS,
    P188_PAPER_POINTS, PATH_COORDINATE_MODE, RIGHT_ANGLE_WAYPOINTS, ROUNDED_LOOP_SIZES,
    SPIN_PATHS, SPIN_STRAIGHT_LENGTH,
)
from .bezier import BezierPath

LOOP_PATHS = (*ROUNDED_LOOP_SIZES, "circle")
PATH_CHOICES = (
    "platform", "blue-storage", *LOOP_PATHS, *RIGHT_ANGLE_WAYPOINTS, "paper", *SPIN_PATHS,
)


def create_path(robot_xy, name="platform"):
    if name == "paper":
        points = P188_PAPER_POINTS + np.asarray(robot_xy)
        return BezierPath.from_control_points(points, 4 * BEZIER_SAMPLES_PER_SEGMENT + 1)

    geometry = SPIN_PATHS[name][0] if name in SPIN_PATHS else name
    closed = geometry in LOOP_PATHS
    straight = geometry in RIGHT_ANGLE_WAYPOINTS or geometry == "straight"
    if geometry == "circle":
        angle = np.arange(8) * (np.pi / 4)
        waypoints = CIRCLE_RADIUS * np.column_stack((np.sin(angle), 1 - np.cos(angle)))
        waypoints = np.vstack((waypoints, waypoints[0]))
    elif geometry in ROUNDED_LOOP_SIZES:
        waypoints = np.array([
            [0, 0], [0.32, 0], [0.5, 0.18], [0.5, 0.5], [0.5, 0.82],
            [0.32, 1], [0, 1], [-0.32, 1], [-0.5, 0.82],
            [-0.5, 0.5], [-0.5, 0.18], [-0.32, 0], [0, 0],
        ]) * ROUNDED_LOOP_SIZES[geometry]
    elif geometry in RIGHT_ANGLE_WAYPOINTS:
        waypoints = np.array(RIGHT_ANGLE_WAYPOINTS[geometry], dtype=float)
    elif geometry == "straight":
        waypoints = np.array([[0.0, 0.0], [SPIN_STRAIGHT_LENGTH, 0.0]])
    elif geometry == "platform":
        waypoints = BEZIER_WAYPOINTS.copy()
    elif geometry == "blue-storage":
        waypoints = BLUE_STORAGE_WAYPOINTS.copy()
    else:
        raise ValueError(f"Unknown path: {name}")
    if geometry != "platform" or PATH_COORDINATE_MODE.lower() == "relative":
        waypoints += np.asarray(robot_xy)

    path = BezierPath(
        waypoints,
        BEZIER_SAMPLES_PER_SEGMENT,
        BEZIER_SMOOTHNESS,
        closed=closed,
        straight=straight,
    )
    print(f"Bezier ({name}): {len(path.waypoints)} waypoints, "
          f"{len(path.segments)} segments, {path.total_length:.3f} m")
    return path
