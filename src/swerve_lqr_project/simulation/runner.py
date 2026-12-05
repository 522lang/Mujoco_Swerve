"""State and control loop shared by interactive and headless runs."""
import math
from time import perf_counter

import mujoco
import numpy as np

from ..config import (
    ACTUAL_TRACE_MIN_DISTANCE, CONTROL_DT, DEFAULT_MAP, MAP_DEFAULT_PATHS,
    MAP_MODELS, MAX_ACTUAL_TRACE_POINTS, P188_CONTROL_DT, SPIN_PATHS,
)
from ..controllers.lqr_controller import LQRBezierTracker
from ..kinematics.mujoco_drive import P188WheelDrive, drive, initialize as init_swerve
from ..kinematics.robot import VelocityEstimator, get_pose, world_to_body, wrap_angle
from ..paths.presets import create_path


def reset_sim(model, data, home_id):
    """把仿真重置到 home 关键帧（无关键帧则用默认状态）。"""
    if home_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)


class TrackingSimulation:
    def __init__(self, controller, path_name=None, *, map_name=DEFAULT_MAP):
        self.controller = controller
        self.map_name = map_name
        self.path_name = MAP_DEFAULT_PATHS[map_name] if path_name is None else path_name
        self.model = mujoco.MjModel.from_xml_path(MAP_MODELS[map_name])
        self.data = mujoco.MjData(self.model)
        self.home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, f"{map_name}_home")
        if self.home_id < 0:
            self.home_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        init_swerve(self.model)
        self.estimator = VelocityEstimator(self.data)
        if controller == "p188":
            self.steps = max(1, round(P188_CONTROL_DT / self.model.opt.timestep))
            self.dt = self.steps * self.model.opt.timestep
        self.reset()

    def reset(self):
        reset_sim(self.model, self.data, self.home_id)
        x, y, yaw = get_pose(self.data)
        self.estimator.reset(self.data)
        self.path = create_path((x, y), self.path_name)
        if self.controller == "p188":
            from ..controllers.p188_controller import P188BezierTracker

            self.tracker = P188BezierTracker(
                self.path, yaw, self.dt, self.path_name == "paper",
                spin=SPIN_PATHS.get(self.path_name),
            )
            self.wheel_drive = P188WheelDrive(self.data)
        else:
            # LQR 的角速度未接入舵轮，新路线按位置和进度判定到达。
            self.tracker = LQRBezierTracker(
                self.path, require_final_yaw=self.path_name == "platform"
            )
        self.trace = [np.array([x, y])]
        self.result = None
        self.finished = False

    def step(self):
        data = self.data
        pose = get_pose(data)
        vx, vy, omega, dt = self.estimator.update(data)
        pos = np.array(pose[:2])
        if np.linalg.norm(pos - self.trace[-1]) >= ACTUAL_TRACE_MIN_DISTANCE:
            self.trace.append(pos)
            if len(self.trace) > MAX_ACTUAL_TRACE_POINTS:
                self.trace.pop(0)

        command = np.zeros(3)
        if self.controller == "p188":
            wheels = self.wheel_drive
            angles, speeds = wheels.angles, np.zeros_like(wheels.angles)
            if not self.finished:
                self.result = self.tracker.update(
                    pose, (vx, vy, omega), angles, wheels.measured_angles(data)
                )
                command = self.result["body_velocity"]
                angles = self.result["wheel_angles"]
                speeds = self.result["wheel_speeds"]
                self.finished = self.result["done"]
            wheels.apply(self.model, data, angles, speeds, self.steps)
        else:
            if not self.finished:
                self.result = self.tracker.update(*pose, vx, vy, omega, dt)
                command[:2] = world_to_body(
                    self.result["world_vx"], self.result["world_vy"], pose[2]
                )
                command[2] = self.result["omega"]
                self.finished = self.result["done"]
            # 原 LQR 模式的轮速符号和禁用偏航的接线。
            drive(data, -command[0], -command[1], 0.0)
            sim_start = data.time
            while data.time - sim_start < CONTROL_DT:
                mujoco.mj_step(self.model, data)
        return command

    def print_status(self, command, *, wall_time=None):
        x, y, yaw = get_pose(self.data)
        result = self.result
        distance = np.linalg.norm(self.path.p3 - [x, y])
        yaw_error = result["final_yaw_error"]
        if self.controller == "p188":
            yaw_error = self.tracker.yaw + wrap_angle(yaw - self.tracker.yaw) - self.tracker.final_yaw
        wall_status = "" if wall_time is None else f"wall={wall_time:6.2f} "
        print(
            f"t={self.data.time:6.2f} {wall_status}x={x:6.3f} y={y:6.3f} "
            f"yaw={math.degrees(yaw):7.2f}° "
            f"vx={command[0]:5.2f} vy={command[1]:5.2f} w={command[2]:5.2f} "
            f"ex={result['error_x']:6.3f} ey={result['error_y']:6.3f} "
            f"end={distance:5.3f} "
            f"yaw_err={math.degrees(yaw_error):6.2f}°"
        )


def run_headless(sim, duration):
    last_print = -1.0
    start = perf_counter()
    steps = 0
    while sim.data.time < duration:
        command = sim.step()
        steps += 1
        if sim.data.time - last_print >= 0.5:
            sim.print_status(command)
            last_print = sim.data.time
    sim.print_status(command)
    status = "已到达" if sim.finished else "跟踪中"
    print(f"{sim.controller.upper()} | {status} | {steps} 步，耗时 {perf_counter() - start:.2f} s")
