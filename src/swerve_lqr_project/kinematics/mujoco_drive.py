"""MuJoCo actuator binding and low-level wheel commands."""
import math
from dataclasses import dataclass
import numpy as np
import mujoco
from ..config import (
    WHEEL_RADIUS,
    MIN_V_THRESHOLD, WHEEL_SPEED_LIMIT, STEER_BASE_OFFSET,
)
from .robot import get_pose
from .swerve import MODULE_POSITIONS

def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))

@dataclass
class Module:
    name: str
    x: float
    y: float
    base_offset: float = STEER_BASE_OFFSET
    steer_dir: float = 1.0
    wheel_dir: float = 1.0
    steer_act: int = -1
    wheel_act: int = -1
    steer_qpos: int = -1

MODULES = [
    Module(name, x, y) for name, (x, y) in MODULE_POSITIONS.items()
]

def initialize(model):
    for m in MODULES:
        m.steer_act = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{m.name}_steer_act")
        m.wheel_act = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{m.name}_wheel_act")
        jid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, f"{m.name}_steer")
        m.steer_qpos = model.jnt_qposadr[jid]

def drive(data, vx, vy, omega):
    for m in MODULES:
        wheel_vx = vx - omega*m.y
        wheel_vy = vy + omega*m.x
        linear_speed = math.hypot(wheel_vx, wheel_vy)
        current = float(data.qpos[m.steer_qpos])

        if linear_speed > MIN_V_THRESHOLD:
            raw = math.atan2(wheel_vy, wheel_vx)
            target = (raw - m.base_offset) * m.steer_dir
            delta = wrap_angle(target - current)
            drive_sign = 1.0

            if delta > math.pi/2:
                delta -= math.pi
                drive_sign = -1.0
            elif delta < -math.pi/2:
                delta += math.pi
                drive_sign = -1.0

            steer_target = current + delta
            steer_scale = max(0.0, math.cos(delta))**3
            wheel_speed = (
                linear_speed / WHEEL_RADIUS
                * steer_scale * m.wheel_dir * drive_sign
            )
        else:
            home = (math.atan2(-m.y, -m.x) - m.base_offset) * m.steer_dir
            delta = wrap_angle(home - current)
            if delta > math.pi/2:
                delta -= math.pi
            elif delta < -math.pi/2:
                delta += math.pi
            steer_target = current + delta
            wheel_speed = 0.0

        data.ctrl[m.steer_act] = steer_target
        data.ctrl[m.wheel_act] = float(
            np.clip(wheel_speed, -WHEEL_SPEED_LIMIT, WHEEL_SPEED_LIMIT)
        )


class P188WheelDrive:
    """Map planned contact velocities to the MuJoCo actuators."""

    def __init__(self, data):
        yaw = get_pose(data)[2]
        self.steer_ids = [m.steer_act for m in MODULES]
        self.wheel_ids = [m.wheel_act for m in MODULES]
        self.steer_qpos = [m.steer_qpos for m in MODULES]
        # Positive wheel rotation rolls along the hinge axis crossed with up.
        axes = np.array([data.joint(f"{m.name}_wheel").xaxis for m in MODULES])
        self.offsets = np.arctan2(-axes[:, 0], axes[:, 1]) - yaw - data.qpos[self.steer_qpos]
        self.angles = self.measured_angles(data)

    def measured_angles(self, data):
        return data.qpos[self.steer_qpos] + self.offsets

    def apply(self, model, data, angles, speeds, steps):
        start = self.angles
        for step in range(1, steps + 1):
            setpoint = start + (step / steps) * (angles - start)
            data.ctrl[self.steer_ids] = setpoint - self.offsets
            # Project onto the measured rolling axis while the steering servo catches up.
            alignment = np.cos(angles - self.measured_angles(data))
            data.ctrl[self.wheel_ids] = speeds * np.maximum(alignment, 0.0) / WHEEL_RADIUS
            mujoco.mj_step(model, data)
        self.angles = angles
