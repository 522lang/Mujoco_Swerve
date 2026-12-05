import glfw
import mujoco
import numpy as np
from config import (
    TRAJECTORY_Z, PATH_DRAW_STRIDE, TOP_VIEW_DISTANCE
)

def _line(scene, a, b, rgba, width):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_LINE,
        np.zeros(3), np.zeros(3), np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32)
    )
    mujoco.mjv_connector(
        g, mujoco.mjtGeom.mjGEOM_LINE, width,
        np.asarray(a, float), np.asarray(b, float)
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1

def _sphere(scene, p, r, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([r, 0.0, 0.0]), np.asarray(p, float),
        np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32)
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1

def draw_path(scene, path):
    pts = path.points
    for i in range(0, len(pts)-PATH_DRAW_STRIDE, PATH_DRAW_STRIDE):
        j = min(i + PATH_DRAW_STRIDE, len(pts)-1)
        _line(
            scene,
            [pts[i,0], pts[i,1], TRAJECTORY_Z],
            [pts[j,0], pts[j,1], TRAJECTORY_Z],
            [1.0, 0.85, 0.1, 1.0], 3.0
        )
    for p in path.waypoints[1:-1]:
        _sphere(scene, [p[0], p[1], TRAJECTORY_Z+0.015],
                0.025, [0.1, 0.9, 1.0, 1.0])
    _sphere(scene, [path.p0[0], path.p0[1], TRAJECTORY_Z+0.01],
            0.035, [0.1, 1.0, 0.1, 1.0])
    _sphere(scene, [path.p3[0], path.p3[1], TRAJECTORY_Z+0.01],
            0.045, [1.0, 0.15, 0.15, 1.0])

def draw_trace(scene, trace):
    for a, b in zip(trace[:-1], trace[1:]):
        _line(
            scene,
            [a[0], a[1], TRAJECTORY_Z+0.005],
            [b[0], b[1], TRAJECTORY_Z+0.005],
            [1.0, 0.1, 0.1, 1.0], 4.0
        )

def draw_tracker(scene, path, result):
    if not result:
        return
    i = result["nearest_index"]
    j = result["lookahead_index"]
    p, q = path.points[i], path.points[j]
    _sphere(scene, [p[0], p[1], TRAJECTORY_Z+0.025],
            0.025, [0.8, 0.1, 1.0, 1.0])
    _sphere(scene, [q[0], q[1], TRAJECTORY_Z+0.03],
            0.035, [0.0, 0.6, 1.0, 1.0])

class CameraController:
    def __init__(self, model, camera):
        self.model = model
        self.camera = camera
        self.top = False
        self.top_distance = TOP_VIEW_DISTANCE
        self.left = self.middle = self.right = False
        self.last_x = self.last_y = 0.0

    def install(self, window):
        glfw.set_mouse_button_callback(window, self.mouse_button)
        glfw.set_cursor_pos_callback(window, self.mouse_move)
        glfw.set_scroll_callback(window, self.scroll)

    def toggle(self, data):
        self.top = not self.top
        if self.top:
            self.update_top(data)
        else:
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.camera.distance = 4.0
            self.camera.azimuth = 90.0
            self.camera.elevation = -45.0
            self.camera.lookat[:] = data.qpos[:3]
        print("视角模式：", "顶部俯视" if self.top else "自由视角")

    def update_top(self, data):
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = data.qpos[:3]
        self.camera.elevation = -90.0
        self.camera.azimuth = 90.0
        self.camera.distance = self.top_distance

    def mouse_button(self, window, button, action, mods):
        self.left = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        self.middle = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
        self.right = glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        self.last_x, self.last_y = glfw.get_cursor_pos(window)

    def mouse_move(self, window, x, y):
        if self.top or not (self.left or self.middle or self.right):
            return

        dx, dy = x-self.last_x, y-self.last_y
        self.last_x, self.last_y = x, y
        h = glfw.get_window_size(window)[1]
        shift = (
            glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        )

        if self.right:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif self.left:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM

        mujoco.mjv_moveCamera(
            self.model, action, dx/h, dy/h, self.camera
        )

    def scroll(self, window, xoffset, yoffset):
        if self.top:
            self.top_distance = float(np.clip(
                self.top_distance - 0.2*yoffset, 0.6, 10.0
            ))
        else:
            mujoco.mjv_moveCamera(
                self.model, mujoco.mjtMouse.mjMOUSE_ZOOM,
                0.0, -0.05*yoffset, self.camera
            )
