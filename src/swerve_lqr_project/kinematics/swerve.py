"""Map chassis motion to steerable-wheel velocities and targets."""
import numpy as np

from ..config import FRONT_WHEEL_X, LEFT_WHEEL_Y, REAR_WHEEL_X, RIGHT_WHEEL_Y

MODULE_POSITIONS = {
    "EN": (FRONT_WHEEL_X, RIGHT_WHEEL_Y),
    "WN": (FRONT_WHEEL_X, LEFT_WHEEL_Y),
    "WS": (REAR_WHEEL_X, LEFT_WHEEL_Y),
    "ES": (REAR_WHEEL_X, RIGHT_WHEEL_Y),
}


def wheel_velocity_matrices(positions):
    """Return the matrix mapping (vx, vy, omega) to each wheel's planar velocity."""
    wheels = np.tile(np.eye(2, 3), (len(positions), 1, 1))
    wheels[:, :, 2] = [[-y, x] for x, y in positions]
    return wheels


def wheel_targets(velocity, rolling_angles):
    """Return the nearest steering angles and signed rolling speeds."""
    speed = np.linalg.norm(velocity, axis=1)
    delta = np.arctan2(velocity[:, 1], velocity[:, 0]) - rolling_angles
    delta = (delta + np.pi) % (2 * np.pi) - np.pi
    reverse = np.abs(delta) > np.pi / 2
    delta[reverse] -= np.sign(delta[reverse]) * np.pi
    stationary = speed < 1e-8
    delta[stationary] = 0.0
    speed[stationary] = 0.0
    return rolling_angles + delta, np.where(reverse, -speed, speed)
