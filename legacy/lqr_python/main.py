import math
import glfw
import mujoco
import numpy as np

from config import (
    MODEL_PATH, CONTROL_DT,
    ACTUAL_TRACE_MIN_DISTANCE, MAX_ACTUAL_TRACE_POINTS
)
from bezier_path import create_path
from lqr_controller import LQRBezierTracker
from robot import get_pose, world_to_body, VelocityEstimator
from swerve import initialize as init_swerve, drive
from view import CameraController, draw_path, draw_trace, draw_tracker

def reset_sim(model, data, home_id):
    if home_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
    else:
        mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

def main():
    if not glfw.init():
        raise RuntimeError("GLFW 初始化失败")

    window = glfw.create_window(
        1280, 720, "Swerve LQR Multi-Bezier", None, None
    )
    glfw.make_context_current(window)
    glfw.swap_interval(1)

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    home_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_KEY, "home"
    )

    reset_sim(model, data, home_id)
    init_swerve(model)

    x, y, _ = get_pose(data)
    path = create_path((x, y))
    tracker = LQRBezierTracker(path)
    estimator = VelocityEstimator(data)

    trace = [np.array([x, y])]
    last_result = None
    finished = False

    camera = mujoco.MjvCamera()
    camera.distance = max(4.0, path.extent*1.4)
    camera.azimuth, camera.elevation = 90.0, -45.0
    camera.lookat[:] = [path.center[0], path.center[1], 0.15]

    option = mujoco.MjvOption()
    scene = mujoco.MjvScene(model, maxgeom=10000)
    context = mujoco.MjrContext(
        model, mujoco.mjtFontScale.mjFONTSCALE_150.value
    )
    cam = CameraController(model, camera)
    cam.install(window)

    last_r = last_t = False
    last_print = -1.0

    print("R: 重置  T: 顶视/自由视角  ESC: 退出")

    while not glfw.window_should_close(window):
        if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
            glfw.set_window_should_close(window, True)

        r = glfw.get_key(window, glfw.KEY_R) == glfw.PRESS
        if r and not last_r:
            reset_sim(model, data, home_id)
            x, y, _ = get_pose(data)
            path = create_path((x, y))
            tracker = LQRBezierTracker(path)
            estimator.reset(data)
            trace = [np.array([x, y])]
            last_result = None
            finished = False
            print("已重置")
        last_r = r

        t = glfw.get_key(window, glfw.KEY_T) == glfw.PRESS
        if t and not last_t:
            cam.toggle(data)
        last_t = t

        x, y, yaw = get_pose(data)
        vx, vy, omega, dt = estimator.update(data)

        p = np.array([x, y])
        if np.linalg.norm(p - trace[-1]) >= ACTUAL_TRACE_MIN_DISTANCE:
            trace.append(p)
            if len(trace) > MAX_ACTUAL_TRACE_POINTS:
                trace.pop(0)

        if not finished:
            result = tracker.update(x, y, yaw, vx, vy, omega, dt)
            last_result = result
            vx_body, vy_body = world_to_body(
                result["world_vx"], result["world_vy"], yaw
            )
            omega_cmd = result["omega"]
            finished = result["done"]
        else:
            result = {
                "distance_to_end": 0.0,
                "error_x": 0.0,
                "error_y": 0.0,
                "final_yaw_error": 0.0,
                "done": True,
            }
            vx_body = vy_body = omega_cmd = 0.0

        # 保留原程序的整体符号约定
        drive(data, -vx_body, -vy_body, -omega_cmd)

        sim_start = data.time
        while data.time - sim_start < CONTROL_DT:
            mujoco.mj_step(model, data)

        if data.time - last_print >= 0.5:
            last_print = data.time
            print(
                f"t={data.time:6.2f} x={x:6.3f} y={y:6.3f} "
                f"yaw={math.degrees(yaw):7.2f}° "
                f"vx={vx_body:5.2f} vy={vy_body:5.2f} w={omega_cmd:5.2f} "
                f"ex={result.get('error_x',0):6.3f} "
                f"ey={result.get('error_y',0):6.3f} "
                f"end={result['distance_to_end']:5.3f} "
                f"yaw_err={math.degrees(result.get('final_yaw_error',0)):6.2f}°"
            )

        glfw.set_window_title(
            window,
            f"Swerve LQR | {'TOP' if cam.top else 'FREE'} | "
            f"x={x:.2f} y={y:.2f} end={result['distance_to_end']:.2f}m"
        )

        if cam.top:
            cam.update_top(data)

        w, h = glfw.get_framebuffer_size(window)
        viewport = mujoco.MjrRect(0, 0, w, h)

        mujoco.mjv_updateScene(
            model, data, option, None, camera,
            mujoco.mjtCatBit.mjCAT_ALL.value, scene
        )
        draw_path(scene, path)
        draw_trace(scene, trace)
        draw_tracker(scene, path, last_result)

        mujoco.mjr_render(viewport, scene, context)
        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()

if __name__ == "__main__":
    main()
