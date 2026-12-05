import math
from dataclasses import dataclass
import numpy as np
import mujoco
from config import (
    WHEEL_RADIUS, FRONT_WHEEL_X, REAR_WHEEL_X,
    LEFT_WHEEL_Y, RIGHT_WHEEL_Y,
    MIN_V_THRESHOLD, WHEEL_SPEED_LIMIT, STEER_BASE_OFFSET,
)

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
    Module("EN", FRONT_WHEEL_X, RIGHT_WHEEL_Y),
    Module("WN", FRONT_WHEEL_X, LEFT_WHEEL_Y),
    Module("WS", REAR_WHEEL_X, LEFT_WHEEL_Y),
    Module("ES", REAR_WHEEL_X, RIGHT_WHEEL_Y),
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
