import math
import glfw
import mujoco
import numpy as np


# ============================================================
# 1. 模型路径与底盘参数
# ============================================================

MODEL_PATH = "envir.xml"

# 保持与你当前驱动脚本一致。
# 如果 XML 中真实碰撞轮半径是 0.04225 m，请同步改成 0.04225。
WHEEL_RADIUS = 0.05

FRONT_WHEEL_X = 0.15261
REAR_WHEEL_X = -0.15261
LEFT_WHEEL_Y = 0.20174
RIGHT_WHEEL_Y = -0.20174

MIN_V_THRESHOLD = 0.001


# ============================================================
# 2. 贝塞尔路径参数
# ============================================================

# 三次贝塞尔曲线的 4 个控制点。
# 实际运行时会以机器人启动位置 P0 为基准生成：
#
# P0 -------- P1
#               \
#                \
#                 P2 -------- P3
#
# 修改下面 3 个相对坐标，就可以设计不同路径。
P1_OFFSET = np.array([1.0, 0.0])
P2_OFFSET = np.array([2.0, 1.5])
P3_OFFSET = np.array([3.0, 1.5])

PATH_SAMPLE_COUNT = 801

# 路径跟踪参数
LOOKAHEAD_DISTANCE = 0.30      # 前视距离 m
CRUISE_SPEED = 0.65            # 巡航速度 m/s
MAX_LINEAR_SPEED = 0.90        # 最大平移速度 m/s
MAX_ANGULAR_SPEED = 1.20       # 最大角速度 rad/s

KP_POSITION = 1.2              # 位置误差反馈
KP_YAW = 5.0                   # 航向误差反馈

SLOWDOWN_DISTANCE = 0.70       # 距终点多少米开始减速
STOP_DISTANCE = 0.06           # 到终点多少米认为完成

# 对输出速度做斜坡限制，避免突然起步
MAX_LINEAR_ACCEL = 1.20        # m/s^2
MAX_ANGULAR_ACCEL = 2.50       # rad/s^2

# 当前 GLFW 显示约 60Hz，所以这里按 1/60s 做速度斜坡
CONTROL_DT = 1.0 / 60.0


# ============================================================
# 3. 基础数学函数
# ============================================================

def normalize_angle(angle):
    """把角度归一化到 [-pi, pi]。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(high, value))


def rate_limit(target, current, max_rate, dt):
    """限制每个控制周期内指令变化速度。"""
    max_delta = max_rate * dt
    delta = clamp(target - current, -max_delta, max_delta)
    return current + delta


# ============================================================
# 4. 三次贝塞尔曲线
# ============================================================

def bezier_point(t, p0, p1, p2, p3):
    """三次贝塞尔曲线上的点 B(t)。"""
    s = 1.0 - t
    return (
        s**3 * p0
        + 3.0 * s**2 * t * p1
        + 3.0 * s * t**2 * p2
        + t**3 * p3
    )


def bezier_derivative(t, p0, p1, p2, p3):
    """三次贝塞尔曲线一阶导数，用于求切线方向。"""
    s = 1.0 - t
    return (
        3.0 * s**2 * (p1 - p0)
        + 6.0 * s * t * (p2 - p1)
        + 3.0 * t**2 * (p3 - p2)
    )


class BezierPath:
    """离散化后的贝塞尔路径。"""

    def __init__(self, p0, p1, p2, p3, sample_count=801):
        self.p0 = np.asarray(p0, dtype=float)
        self.p1 = np.asarray(p1, dtype=float)
        self.p2 = np.asarray(p2, dtype=float)
        self.p3 = np.asarray(p3, dtype=float)

        self.t_values = np.linspace(0.0, 1.0, sample_count)

        self.points = np.array([
            bezier_point(t, self.p0, self.p1, self.p2, self.p3)
            for t in self.t_values
        ])

        # 计算离散路径的累计弧长，便于按“米”寻找前视点
        segment_length = np.linalg.norm(
            np.diff(self.points, axis=0),
            axis=1
        )

        self.arc_length = np.concatenate(
            ([0.0], np.cumsum(segment_length))
        )

        self.total_length = float(self.arc_length[-1])


# ============================================================
# 5. 贝塞尔路径跟踪器
# ============================================================

class BezierTracker:

    def __init__(self, path):
        self.path = path
        self.progress_index = 0

    def reset(self):
        self.progress_index = 0

    def find_nearest_index(self, position):
        """
        在当前位置附近向前搜索最近路径点。
        progress_index 单调向前，防止跟踪过程中突然跳回旧路径。
        """
        start = max(0, self.progress_index - 5)
        end = min(
            len(self.path.points),
            self.progress_index + 220
        )

        local_points = self.path.points[start:end]
        dist2 = np.sum((local_points - position) ** 2, axis=1)

        nearest = start + int(np.argmin(dist2))
        self.progress_index = max(self.progress_index, nearest)

        return self.progress_index

    def find_lookahead_index(self, nearest_index):
        """从最近点沿路径向前 LOOKAHEAD_DISTANCE 米。"""
        target_s = (
            self.path.arc_length[nearest_index]
            + LOOKAHEAD_DISTANCE
        )

        idx = int(
            np.searchsorted(
                self.path.arc_length,
                target_s
            )
        )

        return min(idx, len(self.path.points) - 1)

    def update(self, x, y, yaw):
        """
        输入：
            当前底盘世界坐标 x, y, yaw

        输出：
            world_vx, world_vy, omega
            以及调试信息
        """
        position = np.array([x, y], dtype=float)

        nearest_index = self.find_nearest_index(position)
        lookahead_index = self.find_lookahead_index(nearest_index)

        lookahead_point = self.path.points[lookahead_index]
        t = self.path.t_values[lookahead_index]

        # --------------------------------------------------------
        # 曲线切线方向
        # --------------------------------------------------------
        tangent = bezier_derivative(
            t,
            self.path.p0,
            self.path.p1,
            self.path.p2,
            self.path.p3
        )

        tangent_norm = np.linalg.norm(tangent)

        if tangent_norm > 1e-9:
            tangent = tangent / tangent_norm
        else:
            tangent = np.array([1.0, 0.0])

        # --------------------------------------------------------
        # 剩余路径长度与减速
        # --------------------------------------------------------
        remaining_length = (
            self.path.total_length
            - self.path.arc_length[nearest_index]
        )

        # 离终点越近，前馈速度越小
        slowdown_scale = clamp(
            remaining_length / SLOWDOWN_DISTANCE,
            0.0,
            1.0
        )

        feedforward_speed = CRUISE_SPEED * slowdown_scale

        # --------------------------------------------------------
        # 前馈 + 位置误差反馈
        #
        # 1. tangent * speed：沿贝塞尔曲线切线前进
        # 2. KP_POSITION*(lookahead-position)：把底盘拉向前视点
        # --------------------------------------------------------
        feedforward = feedforward_speed * tangent

        position_error = lookahead_point - position
        feedback = KP_POSITION * position_error

        world_velocity = feedforward + feedback

        speed = np.linalg.norm(world_velocity)

        if speed > MAX_LINEAR_SPEED:
            world_velocity = (
                world_velocity / speed
                * MAX_LINEAR_SPEED
            )

        # --------------------------------------------------------
        # 航向沿贝塞尔曲线切线
        # --------------------------------------------------------
        target_yaw = math.atan2(
            tangent[1],
            tangent[0]
        )

        yaw_error = normalize_angle(
            target_yaw - yaw
        )

        omega = clamp(
            KP_YAW * yaw_error,
            -MAX_ANGULAR_SPEED,
            MAX_ANGULAR_SPEED
        )

        distance_to_end = float(
            np.linalg.norm(
                self.path.p3 - position
            )
        )

        done = (
            distance_to_end < STOP_DISTANCE
            and remaining_length < 0.10
        )

        if done:
            world_velocity[:] = 0.0
            omega = 0.0

        return {
            "world_vx": float(world_velocity[0]),
            "world_vy": float(world_velocity[1]),
            "omega": float(omega),
            "target_yaw": float(target_yaw),
            "nearest_index": nearest_index,
            "lookahead_index": lookahead_index,
            "distance_to_end": distance_to_end,
            "remaining_length": remaining_length,
            "done": done,
        }


# ============================================================
# 6. 舵轮模块
# ============================================================

class SwerveModule:

    def __init__(
        self,
        name,
        x,
        y,
        base_offset=-0.9014,
        steer_dir=1.0,
        wheel_dir=1.0
    ):
        self.name = name
        self.x = x
        self.y = y

        self.base_offset = base_offset
        self.steer_dir = steer_dir
        self.wheel_dir = wheel_dir

        self.steer_actuator_id = -1
        self.wheel_actuator_id = -1
        self.steer_qpos_adr = -1


modules = [
    SwerveModule("EN", FRONT_WHEEL_X, RIGHT_WHEEL_Y),
    SwerveModule("WN", FRONT_WHEEL_X, LEFT_WHEEL_Y),
    SwerveModule("WS", REAR_WHEEL_X, LEFT_WHEEL_Y),
    SwerveModule("ES", REAR_WHEEL_X, RIGHT_WHEEL_Y),
]


# ============================================================
# 7. 获取 MuJoCo ID
# ============================================================

def initialize_swerve_ids(model):

    for module in modules:

        steer_act_name = f"{module.name}_steer_act"
        wheel_act_name = f"{module.name}_wheel_act"
        steer_joint_name = f"{module.name}_steer"

        module.steer_actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            steer_act_name
        )

        module.wheel_actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            wheel_act_name
        )

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            steer_joint_name
        )

        if joint_id >= 0:
            module.steer_qpos_adr = model.jnt_qposadr[joint_id]

        if (
            module.steer_actuator_id < 0
            or module.wheel_actuator_id < 0
            or module.steer_qpos_adr < 0
        ):
            raise RuntimeError(
                f"{module.name} 舵轮 ID 获取失败，请检查 XML 名称"
            )

        print(
            f"{module.name}: "
            f"steer_act={module.steer_actuator_id}, "
            f"wheel_act={module.wheel_actuator_id}, "
            f"steer_qpos={module.steer_qpos_adr}"
        )


# ============================================================
# 8. 舵轮逆运动学
# ============================================================

def swerve_drive_solve(
    model,
    data,
    vx_cmd,
    vy_cmd,
    omega_cmd
):
    """
    输入为【车体坐标系】速度：
        vx_cmd     X 前后速度 m/s
        vy_cmd     Y 横移速度 m/s
        omega_cmd  绕 Z 轴角速度 rad/s
    """

    for module in modules:

        # 每个轮子的局部速度矢量
        wheel_vx = vx_cmd - omega_cmd * module.y
        wheel_vy = vy_cmd + omega_cmd * module.x

        wheel_linear_speed = math.hypot(
            wheel_vx,
            wheel_vy
        )

        current_steer = float(
            data.qpos[module.steer_qpos_adr]
        )

        if wheel_linear_speed > MIN_V_THRESHOLD:

            # ----------------------------------------------------
            # 目标舵角
            # ----------------------------------------------------
            raw_target = math.atan2(
                wheel_vy,
                wheel_vx
            )

            target_angle = (
                raw_target
                - module.base_offset
            ) * module.steer_dir

            delta = normalize_angle(
                target_angle - current_steer
            )

            drive_mult = 1.0

            # ----------------------------------------------------
            # 最短舵角优化：
            # 如果要转超过 90°，舵角少转 180°，轮速反向
            # ----------------------------------------------------
            if delta > math.pi / 2.0:
                delta -= math.pi
                drive_mult = -1.0

            elif delta < -math.pi / 2.0:
                delta += math.pi
                drive_mult = -1.0

            steer_target = current_steer + delta

            # ----------------------------------------------------
            # 你已经加入的三次余弦补偿
            # ----------------------------------------------------
            steer_scale = max(
                0.0,
                math.cos(delta)
            ) ** 3

            wheel_target_speed = (
                wheel_linear_speed
                / WHEEL_RADIUS
                * steer_scale
            )

            wheel_target_speed *= module.wheel_dir
            wheel_target_speed *= drive_mult

        else:
            # ----------------------------------------------------
            # 不使用 X-lock：
            # 停车时保持当前舵角，只让轮子停止。
            # ----------------------------------------------------
            steer_target = current_steer
            wheel_target_speed = 0.0

        wheel_target_speed = float(
            np.clip(
                wheel_target_speed,
                -60.0,
                60.0
            )
        )

        data.ctrl[
            module.steer_actuator_id
        ] = steer_target

        data.ctrl[
            module.wheel_actuator_id
        ] = wheel_target_speed


# ============================================================
# 9. 底盘世界坐标姿态
# ============================================================

def get_base_pose(data):
    """
    base_link 是 freejoint，因此：

    qpos[0:3] = 世界坐标 xyz
    qpos[3:7] = 四元数 qw qx qy qz
    """

    x = float(data.qpos[0])
    y = float(data.qpos[1])

    qw = float(data.qpos[3])
    qx = float(data.qpos[4])
    qy = float(data.qpos[5])
    qz = float(data.qpos[6])

    yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz)
    )

    return x, y, yaw


def world_to_body_velocity(
    world_vx,
    world_vy,
    yaw
):
    """
    将世界坐标系速度旋转到车体坐标系。

        [vx_body]   [ cos(yaw)  sin(yaw)] [vx_world]
        [vy_body] = [-sin(yaw)  cos(yaw)] [vy_world]
    """

    c = math.cos(yaw)
    s = math.sin(yaw)

    body_vx = (
        world_vx * c
        + world_vy * s
    )

    body_vy = (
        -world_vx * s
        + world_vy * c
    )

    return body_vx, body_vy


# ============================================================
# 10. GLFW 相机
# ============================================================

button_left = False
button_middle = False
button_right = False

last_mouse_x = 0.0
last_mouse_y = 0.0

model = None
scene = None
camera = None


def mouse_button_callback(window, button, action, mods):

    global button_left
    global button_middle
    global button_right
    global last_mouse_x
    global last_mouse_y

    button_left = (
        glfw.get_mouse_button(
            window,
            glfw.MOUSE_BUTTON_LEFT
        ) == glfw.PRESS
    )

    button_middle = (
        glfw.get_mouse_button(
            window,
            glfw.MOUSE_BUTTON_MIDDLE
        ) == glfw.PRESS
    )

    button_right = (
        glfw.get_mouse_button(
            window,
            glfw.MOUSE_BUTTON_RIGHT
        ) == glfw.PRESS
    )

    last_mouse_x, last_mouse_y = glfw.get_cursor_pos(window)


def mouse_move_callback(window, xpos, ypos):

    global last_mouse_x
    global last_mouse_y

    if (
        not button_left
        and not button_middle
        and not button_right
    ):
        return

    dx = xpos - last_mouse_x
    dy = ypos - last_mouse_y

    last_mouse_x = xpos
    last_mouse_y = ypos

    _, height = glfw.get_window_size(window)

    if height <= 0:
        return

    shift_pressed = (
        glfw.get_key(
            window,
            glfw.KEY_LEFT_SHIFT
        ) == glfw.PRESS
        or
        glfw.get_key(
            window,
            glfw.KEY_RIGHT_SHIFT
        ) == glfw.PRESS
    )

    if button_right:
        action = (
            mujoco.mjtMouse.mjMOUSE_MOVE_H
            if shift_pressed
            else mujoco.mjtMouse.mjMOUSE_MOVE_V
        )

    elif button_left:
        action = (
            mujoco.mjtMouse.mjMOUSE_ROTATE_H
            if shift_pressed
            else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        )

    else:
        action = mujoco.mjtMouse.mjMOUSE_ZOOM

    mujoco.mjv_moveCamera(
        model,
        action,
        dx / height,
        dy / height,
        camera
    )


def scroll_callback(window, xoffset, yoffset):

    mujoco.mjv_moveCamera(
        model,
        mujoco.mjtMouse.mjMOUSE_ZOOM,
        0.0,
        -0.05 * yoffset,
        camera
    )


# ============================================================
# 11. 创建以当前机器人位置为起点的贝塞尔路径
# ============================================================

def create_bezier_from_current_pose(data):

    x, y, _ = get_base_pose(data)

    p0 = np.array([x, y], dtype=float)
    p1 = p0 + P1_OFFSET
    p2 = p0 + P2_OFFSET
    p3 = p0 + P3_OFFSET

    path = BezierPath(
        p0,
        p1,
        p2,
        p3,
        PATH_SAMPLE_COUNT
    )

    print("\n================ Bezier Path ================")
    print(f"P0 = ({p0[0]:.3f}, {p0[1]:.3f})")
    print(f"P1 = ({p1[0]:.3f}, {p1[1]:.3f})")
    print(f"P2 = ({p2[0]:.3f}, {p2[1]:.3f})")
    print(f"P3 = ({p3[0]:.3f}, {p3[1]:.3f})")
    print(f"路径长度 ≈ {path.total_length:.3f} m")
    print("=============================================\n")

    return path


# ============================================================
# 12. 主程序
# ============================================================

def main():

    global model
    global scene
    global camera

    # --------------------------------------------------------
    # GLFW
    # --------------------------------------------------------
    if not glfw.init():
        raise RuntimeError("GLFW 初始化失败")

    window = glfw.create_window(
        1280,
        720,
        "Swerve Chassis - Bezier Path Tracking",
        None,
        None
    )

    if window is None:
        glfw.terminate()
        raise RuntimeError("无法创建 GLFW 窗口")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    # --------------------------------------------------------
    # MuJoCo
    # --------------------------------------------------------
    print(f"\n正在加载模型：{MODEL_PATH}")

    model = mujoco.MjModel.from_xml_path(
        MODEL_PATH
    )

    data = mujoco.MjData(model)

    # home keyframe
    home_key_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_KEY,
        "home"
    )

    if home_key_id >= 0:
        mujoco.mj_resetDataKeyframe(
            model,
            data,
            home_key_id
        )

    mujoco.mj_forward(
        model,
        data
    )

    initialize_swerve_ids(model)

    # --------------------------------------------------------
    # 贝塞尔路径
    # --------------------------------------------------------
    path = create_bezier_from_current_pose(data)
    tracker = BezierTracker(path)

    # 当前真正输出给底盘的速度，用于加速度限制
    current_vx_cmd = 0.0
    current_vy_cmd = 0.0
    current_omega_cmd = 0.0

    tracking_finished = False
    finish_printed = False

    # --------------------------------------------------------
    # 渲染
    # --------------------------------------------------------
    camera = mujoco.MjvCamera()
    option = mujoco.MjvOption()

    scene = mujoco.MjvScene(
        model,
        maxgeom=10000
    )

    context = mujoco.MjrContext(
        model,
        mujoco.mjtFontScale.mjFONTSCALE_150.value
    )

    camera.distance = 4.0
    camera.azimuth = 90
    camera.elevation = -45

    # 初始观察点放在路径中部附近
    camera.lookat[:] = [
        path.p0[0] + 1.5,
        path.p0[1] + 0.75,
        0.15
    ]

    glfw.set_mouse_button_callback(
        window,
        mouse_button_callback
    )

    glfw.set_cursor_pos_callback(
        window,
        mouse_move_callback
    )

    glfw.set_scroll_callback(
        window,
        scroll_callback
    )

    # R 键上升沿
    last_r_state = False

    last_print_time = -1.0

    print("=" * 65)
    print("Bezier 路径跟踪已启动")
    print("R    : 重置模型并重新生成贝塞尔路径")
    print("ESC  : 退出")
    print("=" * 65)

    # ========================================================
    # 主循环
    # ========================================================
    while not glfw.window_should_close(window):

        # ----------------------------------------------------
        # ESC
        # ----------------------------------------------------
        if glfw.get_key(
            window,
            glfw.KEY_ESCAPE
        ) == glfw.PRESS:

            glfw.set_window_should_close(
                window,
                True
            )

        # ----------------------------------------------------
        # R 重置
        # ----------------------------------------------------
        current_r_state = (
            glfw.get_key(
                window,
                glfw.KEY_R
            ) == glfw.PRESS
        )

        if current_r_state and not last_r_state:

            if home_key_id >= 0:
                mujoco.mj_resetDataKeyframe(
                    model,
                    data,
                    home_key_id
                )
            else:
                mujoco.mj_resetData(
                    model,
                    data
                )

            mujoco.mj_forward(
                model,
                data
            )

            path = create_bezier_from_current_pose(data)
            tracker = BezierTracker(path)

            current_vx_cmd = 0.0
            current_vy_cmd = 0.0
            current_omega_cmd = 0.0

            tracking_finished = False
            finish_printed = False

            print("机器人与贝塞尔路径已重置")

        last_r_state = current_r_state

        # ----------------------------------------------------
        # 当前底盘世界坐标
        # ----------------------------------------------------
        x, y, yaw = get_base_pose(data)

        # ----------------------------------------------------
        # 贝塞尔跟踪器输出世界坐标速度
        # ----------------------------------------------------
        if not tracking_finished:

            result = tracker.update(
                x,
                y,
                yaw
            )

            target_vx_body, target_vy_body = (
                world_to_body_velocity(
                    result["world_vx"],
                    result["world_vy"],
                    yaw
                )
            )

            target_omega = result["omega"]

            if result["done"]:
                tracking_finished = True
                target_vx_body = 0.0
                target_vy_body = 0.0
                target_omega = 0.0

        else:
            result = {
                "distance_to_end": 0.0,
                "remaining_length": 0.0,
                "done": True
            }

            target_vx_body = 0.0
            target_vy_body = 0.0
            target_omega = 0.0

        # ----------------------------------------------------
        # 速度斜坡限制
        # ----------------------------------------------------
        current_vx_cmd = rate_limit(
            target_vx_body,
            current_vx_cmd,
            MAX_LINEAR_ACCEL,
            CONTROL_DT
        )

        current_vy_cmd = rate_limit(
            target_vy_body,
            current_vy_cmd,
            MAX_LINEAR_ACCEL,
            CONTROL_DT
        )

        current_omega_cmd = rate_limit(
            target_omega,
            current_omega_cmd,
            MAX_ANGULAR_ACCEL,
            CONTROL_DT
        )

        # ----------------------------------------------------
        # 交给你现有的舵轮驱动器
        # ----------------------------------------------------
        swerve_drive_solve(
            model,
            data,
            -current_vx_cmd,
            -current_vy_cmd,
            -current_omega_cmd
        )

        # ----------------------------------------------------
        # 每帧仿真约 1/60 秒
        # ----------------------------------------------------
        sim_start = data.time

        while (
            data.time - sim_start
            < 1.0 / 60.0
        ):
            mujoco.mj_step(
                model,
                data
            )

        # ----------------------------------------------------
        # 调试输出
        # ----------------------------------------------------
        if data.time - last_print_time >= 0.5:
            last_print_time = data.time

            print(
                f"t={data.time:6.2f}  "
                f"x={x:6.3f}  "
                f"y={y:6.3f}  "
                f"yaw={math.degrees(yaw):7.2f} deg  "
                f"vx={current_vx_cmd:5.2f}  "
                f"vy={current_vy_cmd:5.2f}  "
                f"w={current_omega_cmd:5.2f}  "
                f"end_dist={result['distance_to_end']:5.3f}"
            )

        if tracking_finished and not finish_printed:
            print("\n贝塞尔路径跟踪完成。\n")
            finish_printed = True

        # 更新窗口标题，方便观察状态
        glfw.set_window_title(
            window,
            (
                "Swerve Bezier Tracking | "
                f"x={x:.2f} y={y:.2f} "
                f"yaw={math.degrees(yaw):.1f} deg "
                f"end={result['distance_to_end']:.2f} m"
            )
        )

        # ----------------------------------------------------
        # 渲染
        # ----------------------------------------------------
        width, height = glfw.get_framebuffer_size(
            window
        )

        viewport = mujoco.MjrRect(
            0,
            0,
            width,
            height
        )

        mujoco.mjv_updateScene(
            model,
            data,
            option,
            None,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL.value,
            scene
        )

        mujoco.mjr_render(
            viewport,
            scene,
            context
        )

        glfw.swap_buffers(
            window
        )

        glfw.poll_events()

    glfw.terminate()


# ============================================================
# 13. 程序入口
# ============================================================

if __name__ == "__main__":
    main()
