"""GLFW event loop and real-time MuJoCo playback."""
import math
from time import perf_counter

import glfw
import mujoco
import numpy as np

from ..config import CONTROL_DT, VIEWER_MAX_CATCH_UP
from ..kinematics.robot import get_pose
from .rendering import CameraController, draw_path, draw_trace, draw_tracker


def run_viewer(sim):
    if not glfw.init():
        raise RuntimeError("GLFW 初始化失败")
    try:
        label = f"{sim.controller.upper()} | {sim.map_name}"
        window = glfw.create_window(1280, 720, f"Swerve {label}", None, None)
        if not window:
            raise RuntimeError("GLFW 窗口创建失败")
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        model, data = sim.model, sim.data
        step_dt = (
            sim.dt if sim.controller == "p188"
            else math.ceil(CONTROL_DT / model.opt.timestep) * model.opt.timestep
        )
        camera = mujoco.MjvCamera()
        if sim.map_name == "flat":
            camera.distance = max(4.0, sim.path.extent * 1.4)
            camera.azimuth, camera.elevation = 90.0, -45.0
            camera.lookat[:] = [*sim.path.center, 0.15]
        else:
            mujoco.mjv_defaultFreeCamera(model, camera)
        option = mujoco.MjvOption()
        scene = mujoco.MjvScene(model, maxgeom=10000)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)
        cam = CameraController(model, camera)
        cam.install(window)
        last_r = last_t = False
        last_print = -1.0
        print("R: 重置  T: 顶视/自由视角  ESC: 退出")
        wall_start = clock_origin = perf_counter()

        while not glfw.window_should_close(window):
            if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
                break
            r = glfw.get_key(window, glfw.KEY_R) == glfw.PRESS
            if r and not last_r:
                sim.reset()
                last_print = -1.0
                wall_start = clock_origin = perf_counter()
                print("已重置")
            last_r = r
            t = glfw.get_key(window, glfw.KEY_T) == glfw.PRESS
            if t and not last_t:
                cam.toggle(data)
            last_t = t

            now = perf_counter()
            target_time = now - clock_origin
            # 长时间卡住后，仅补跑一小段，避免窗口长时间无法处理输入。
            if target_time - data.time > VIEWER_MAX_CATCH_UP:
                target_time = data.time + VIEWER_MAX_CATCH_UP
                clock_origin = now - target_time
            command = None
            while target_time - data.time >= step_dt - 1e-9:
                command = sim.step()
            if command is not None and data.time - last_print >= 0.5:
                last_print = data.time
                sim.print_status(command, wall_time=perf_counter() - wall_start)
            x, y, _ = get_pose(data)
            distance = np.linalg.norm(sim.path.p3 - [x, y])
            glfw.set_window_title(
                window,
                f"Swerve {label} | {'TOP' if cam.top else 'FREE'} | "
                f"x={x:.2f} y={y:.2f} end={distance:.2f}m",
            )

            if cam.top:
                cam.update_top(data)
            w, h = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, w, h)
            mujoco.mjv_updateScene(
                model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL.value, scene
            )
            draw_path(scene, sim.path)
            draw_trace(scene, sim.trace)
            draw_tracker(scene, sim.path, sim.result)
            mujoco.mjr_render(viewport, scene, context)
            glfw.swap_buffers(window)
            glfw.poll_events()
    finally:
        glfw.terminate()
