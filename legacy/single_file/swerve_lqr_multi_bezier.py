import math
import glfw
import mujoco
import numpy as np


# ============================================================
# 1. 模型路径与底盘参数
# ============================================================

MODEL_PATH = "envir.xml"


#与xml中定义的轮子半径保持一致
WHEEL_RADIUS = 0.05

FRONT_WHEEL_X = 0.15261
REAR_WHEEL_X = -0.15261
LEFT_WHEEL_Y = 0.20174
RIGHT_WHEEL_Y = -0.20174

MIN_V_THRESHOLD = 0.001


# ============================================================
# 2. 多段贝塞尔路径参数
# ============================================================

# ------------------------------------------------------------
# 在这里直接定义任意数量的二维路径坐标点：
#
#     [x, y]
#
# 路径会严格经过这些点。
# 程序自动在相邻路径点之间生成平滑的三次贝塞尔曲线。
#
# 至少需要 2 个点，可以继续向后任意增加。
# ------------------------------------------------------------

BEZIER_WAYPOINTS = np.array([
    # [ 0.0,  0.0],   # 起点

    # [ 1.2,  0.3],
    # [ 2.5,  1.8],
    # [ 4.0,  3.5],

    # [ 2.0,  4.3],
    # [-0.5,  4.0],
    # [-3.0,  2.8],
    # [-4.2,  0.5],

    # [-3.5, -2.0],
    # [-2.0, -4.0],
    # [ 0.5, -4.3],
    # [ 3.0, -3.5],

    # [ 4.2, -1.5],
    # [ 3.5,  1.0],
    # [ 2.0,  2.5],

    # [ 0.0,  1.5],
    # [-1.8,  0.0],
    # [-2.5, -2.0],

    # [-0.5, -3.0],
    # [ 1.5, -2.0],
    # [ 2.5,  0.0],

    # [ 1.0,  1.5],
    # [ 0.0,  0.5],   # 终点
    [0.0,  0.0],
    [4.0,  0.0],
    [4.0,  4.0],
    [0.0,  4.0],
    [0.0,  0.0]

], dtype=float)

# 坐标模式：
#
# "absolute"
#     上面的坐标就是 MuJoCo 世界坐标。
#
# "relative"
#     上面的坐标会整体加到机器人启动位置上。
#
PATH_COORDINATE_MODE = "absolute"

# 每一段三次贝塞尔曲线的离散采样数。
# 数值越大，曲线越细腻。
BEZIER_SAMPLES_PER_SEGMENT = 120

# 曲线平滑程度。
#
# 1.0  : 推荐值，标准平滑连接
# <1.0 : 更接近折线
# >1.0 : 转弯更圆，但可能出现更明显的过冲
BEZIER_SMOOTHNESS = 1.0


# ============================================================
# LQR 路径跟踪参数
# ============================================================

LOOKAHEAD_DISTANCE = 0.30      # 前视距离 m
MAX_LINEAR_SPEED = 50        # 最大平移速度 m/s
MAX_ANGULAR_SPEED = 50       # 最大角速度 rad/s
STOP_DISTANCE = 0.01           # 到终点多少米认为完成
STOP_YAW_ERROR = math.radians(3.0)  # 终点允许的最大航向误差

# LQR 输出的是世界坐标系加速度：
#     u = [ax, ay, alpha]
#
# 这里做物理约束，防止控制量过猛。
MAX_LINEAR_ACCEL = 100        # 最大平移加速度 m/s^2
MAX_ANGULAR_ACCEL = 100       # 最大角加速度 rad/s^2

# 控制周期约为 60 Hz
CONTROL_DT = 1.0 / 60.0

# ------------------------------------------------------------
# LQR 状态：
#
# x = [x, y, yaw, vx, vy, omega]^T
#
# Q 越大：
#     越重视对应状态误差。
#
# R 越大：
#     越不希望控制加速度太猛烈。
# ------------------------------------------------------------

LQR_Q = np.diag([
    8000.0,   # x 位置误差
    10000.0,   # y 位置误差
    8000.0,   # yaw 误差
    200.0,    # vx 速度误差
    10.0,    # vy 速度误差
    0.0,    # omega 误差
])

LQR_R = np.diag([
    1.5,    # ax 控制代价
    1.5,    # ay 控制代价
    0.8,    # alpha 控制代价
])

# 用有限差分估计底盘速度时增加轻微低通滤波。
# 越接近 1，越相信最新速度测量。
VELOCITY_FILTER_ALPHA = 0.40


# ============================================================
# 轨迹可视化参数
# ============================================================

# 轨迹稍微浮在地面之上，避免与地面产生 Z-fighting
TRAJECTORY_Z = 0.015

# 实际轨迹每移动多少米记录一个点
ACTUAL_TRACE_MIN_DISTANCE = 0.02

# 防止实际轨迹无限增长
MAX_ACTUAL_TRACE_POINTS = 10000

# 目标贝塞尔曲线不需要把 801 个采样点全部画出来，
# 每隔几个点画一段即可。
PATH_DRAW_STRIDE = 4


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
# 4. 任意路径点 -> 多段三次贝塞尔曲线
# ============================================================

def bezier_point(t, p0, p1, p2, p3):
    """三次贝塞尔曲线位置 B(t)。"""

    s = 1.0 - t

    return (
        s**3 * p0
        + 3.0 * s**2 * t * p1
        + 3.0 * s * t**2 * p2
        + t**3 * p3
    )


def bezier_derivative(t, p0, p1, p2, p3):
    """三次贝塞尔曲线一阶导数 B'(t)。"""

    s = 1.0 - t

    return (
        3.0 * s**2 * (p1 - p0)
        + 6.0 * s * t * (p2 - p1)
        + 3.0 * t**2 * (p3 - p2)
    )


def build_bezier_segments(
    waypoints,
    smoothness=1.0
):
    """
    根据任意数量的路径点自动生成多段三次贝塞尔曲线。

    对每个路径点先估计一个切向量，再把相邻两个路径点
    转换成一段三次贝塞尔：

        P0 = 当前路径点
        P3 = 下一个路径点

        P1 = P0 + tangent0 / 3
        P2 = P3 - tangent1 / 3

    这样可以保证：

        1. 曲线严格经过所有 BEZIER_WAYPOINTS；
        2. 相邻曲线段在连接点处方向连续；
        3. 路径点数量可以任意扩展。
    """

    waypoints = np.asarray(
        waypoints,
        dtype=float
    )

    if (
        waypoints.ndim != 2
        or waypoints.shape[1] != 2
    ):
        raise ValueError(
            "BEZIER_WAYPOINTS 必须是 N×2 数组"
        )

    if len(waypoints) < 2:
        raise ValueError(
            "贝塞尔路径至少需要 2 个坐标点"
        )

    # 不允许连续两个点完全重合。
    segment_vectors = np.diff(
        waypoints,
        axis=0
    )

    segment_lengths = np.linalg.norm(
        segment_vectors,
        axis=1
    )

    if np.any(segment_lengths < 1e-9):
        raise ValueError(
            "BEZIER_WAYPOINTS 中存在连续重复坐标点"
        )

    n = len(waypoints)

    # --------------------------------------------------------
    # 估计每个路径点上的切向量。
    #
    # 首尾点：
    #     使用相邻线段方向。
    #
    # 中间点：
    #     使用前一个点到后一个点的中心差分。
    # --------------------------------------------------------

    tangents = np.zeros_like(
        waypoints
    )

    tangents[0] = (
        waypoints[1]
        - waypoints[0]
    )

    tangents[-1] = (
        waypoints[-1]
        - waypoints[-2]
    )

    if n > 2:

        tangents[1:-1] = (
            0.5
            * (
                waypoints[2:]
                - waypoints[:-2]
            )
        )

    tangents *= float(
        smoothness
    )

    segments = []

    for i in range(n - 1):

        p0 = waypoints[i]
        p3 = waypoints[i + 1]

        p1 = (
            p0
            + tangents[i] / 3.0
        )

        p2 = (
            p3
            - tangents[i + 1] / 3.0
        )

        segments.append(
            (
                p0.copy(),
                p1.copy(),
                p2.copy(),
                p3.copy()
            )
        )

    return segments


class BezierPath:
    """
    由任意数量的路径点组成的多段三次贝塞尔路径。

    对外仍然保留：
        path.points
        path.arc_length
        path.total_length
        path.p0
        path.p3

    因此后面的 LQR 跟踪、轨迹绘制和终点判断
    不需要改变整体结构。
    """

    def __init__(
        self,
        waypoints,
        samples_per_segment=120,
        smoothness=1.0
    ):

        self.waypoints = np.asarray(
            waypoints,
            dtype=float
        )

        self.segments = (
            build_bezier_segments(
                self.waypoints,
                smoothness=smoothness
            )
        )

        self.p0 = (
            self.waypoints[0].copy()
        )

        self.p3 = (
            self.waypoints[-1].copy()
        )

        sampled_points = []
        sampled_tangents = []
        sampled_segment_indices = []
        sampled_local_t = []

        segment_count = len(
            self.segments
        )

        for segment_index, (
            p0,
            p1,
            p2,
            p3
        ) in enumerate(self.segments):

            # ----------------------------------------------------
            # 前面的曲线段不采样 t=1，
            # 下一段会从 t=0 开始，因此不会重复路径点。
            #
            # 最后一段包含 t=1，确保最终终点存在。
            # ----------------------------------------------------

            is_last_segment = (
                segment_index
                == segment_count - 1
            )

            t_values = np.linspace(
                0.0,
                1.0,
                samples_per_segment,
                endpoint=is_last_segment
            )

            for t in t_values:

                point = bezier_point(
                    t,
                    p0,
                    p1,
                    p2,
                    p3
                )

                derivative = (
                    bezier_derivative(
                        t,
                        p0,
                        p1,
                        p2,
                        p3
                    )
                )

                derivative_norm = (
                    np.linalg.norm(
                        derivative
                    )
                )

                if derivative_norm > 1e-9:

                    tangent = (
                        derivative
                        / derivative_norm
                    )

                else:

                    # 极少数退化情况下，使用当前段端点方向。
                    chord = p3 - p0

                    chord_norm = (
                        np.linalg.norm(
                            chord
                        )
                    )

                    if chord_norm > 1e-9:

                        tangent = (
                            chord / chord_norm
                        )

                    else:

                        tangent = np.array(
                            [1.0, 0.0]
                        )

                sampled_points.append(
                    point
                )

                sampled_tangents.append(
                    tangent
                )

                sampled_segment_indices.append(
                    segment_index
                )

                sampled_local_t.append(
                    t
                )

        self.points = np.asarray(
            sampled_points,
            dtype=float
        )

        self.tangents = np.asarray(
            sampled_tangents,
            dtype=float
        )

        self.segment_indices = np.asarray(
            sampled_segment_indices,
            dtype=int
        )

        self.local_t_values = np.asarray(
            sampled_local_t,
            dtype=float
        )

        # --------------------------------------------------------
        # 累计弧长
        # --------------------------------------------------------

        segment_length = np.linalg.norm(
            np.diff(
                self.points,
                axis=0
            ),
            axis=1
        )

        self.arc_length = np.concatenate(
            (
                [0.0],
                np.cumsum(
                    segment_length
                )
            )
        )

        self.total_length = float(
            self.arc_length[-1]
        )

        # 用于自由相机自动对准整条路径。
        min_xy = np.min(
            self.points,
            axis=0
        )

        max_xy = np.max(
            self.points,
            axis=0
        )

        self.center = (
            0.5
            * (min_xy + max_xy)
        )

        self.extent = float(
            max(
                max_xy[0] - min_xy[0],
                max_xy[1] - min_xy[1]
            )
        )


# ============================================================
# 5. LQR 贝塞尔路径跟踪器
# ============================================================

def solve_discrete_lqr(A, B, Q, R, max_iter=1000, tol=1e-10):
    """
    使用 Riccati 迭代求离散时间无限时域 LQR 增益 K。

    系统：
        x[k+1] = A x[k] + B u[k]

    代价：
        J = sum(x^T Q x + u^T R u)

    最终控制律：
        u = -K x
    """

    P = Q.copy()

    for _ in range(max_iter):

        BT_P = B.T @ P

        K = np.linalg.solve(
            R + BT_P @ B,
            BT_P @ A
        )

        P_next = (
            Q
            + A.T @ P @ A
            - A.T @ P @ B @ K
        )

        if np.max(
            np.abs(P_next - P)
        ) < tol:

            P = P_next
            break

        P = P_next

    K = np.linalg.solve(
        R + B.T @ P @ B,
        B.T @ P @ A
    )

    return K


class LQRBezierTracker:
    """
    六状态 LQR 贝塞尔轨迹跟踪器。

    状态：
        X = [x, y, yaw, vx, vy, omega]^T

    控制量：
        U = [ax, ay, alpha]^T

    LQR 先求世界坐标系加速度，
    再积分成：
        vx_cmd
        vy_cmd
        omega_cmd

    最后再由 world_to_body_velocity()
    转成车体坐标速度并交给 swerve_drive_solve()。
    """

    def __init__(self, path):

        self.path = path
        self.progress_index = 0

        # --------------------------------------------------------
        # 双积分器离散模型
        #
        # x(k+1) = x + vx*dt + 0.5*ax*dt^2
        # vx(k+1) = vx + ax*dt
        #
        # y、yaw 同理。
        # --------------------------------------------------------

        dt = CONTROL_DT

        self.A = np.eye(6)

        self.A[0, 3] = dt
        self.A[1, 4] = dt
        self.A[2, 5] = dt

        self.B = np.zeros((6, 3))

        self.B[0, 0] = 0.5 * dt * dt
        self.B[1, 1] = 0.5 * dt * dt
        self.B[2, 2] = 0.5 * dt * dt

        self.B[3, 0] = dt
        self.B[4, 1] = dt
        self.B[5, 2] = dt

        self.K = solve_discrete_lqr(
            self.A,
            self.B,
            LQR_Q,
            LQR_R
        )


        print()
        print("========== LQR Gain K ==========")
        print(self.K)
        print("================================")
        print()


    def reset(self):

        self.progress_index = 0



    def find_nearest_index(self, position):
        """
        找机器人附近最近的路径点。

        progress_index 不允许明显向后跳，
        保证参考点沿贝塞尔路径向前推进。
        """

        start = max(
            0,
            self.progress_index - 5
        )

        end = min(
            len(self.path.points),
            self.progress_index + 220
        )

        local_points = self.path.points[
            start:end
        ]

        dist2 = np.sum(
            (local_points - position) ** 2,
            axis=1
        )

        nearest = (
            start
            + int(np.argmin(dist2))
        )

        self.progress_index = max(
            self.progress_index,
            nearest
        )

        return self.progress_index


    def find_lookahead_index(
        self,
        nearest_index
    ):
        """
        从最近点沿路径向前 LOOKAHEAD_DISTANCE 米，
        将这个点作为 LQR 的参考状态位置。
        """

        target_s = (
            self.path.arc_length[nearest_index]
            + LOOKAHEAD_DISTANCE
        )

        index = int(
            np.searchsorted(
                self.path.arc_length,
                target_s
            )
        )

        return min(
            index,
            len(self.path.points) - 1
        )


    def update(
        self,
        x,
        y,
        yaw,
        vx_world,
        vy_world,
        omega,
        dt
    ):
        """
        输入实际状态：

            x, y, yaw
            vx_world, vy_world, omega

        输出：

            世界坐标速度指令
            world_vx_cmd
            world_vy_cmd

            角速度指令
            omega_cmd
        """

        dt = max(
            float(dt),
            1e-4
        )

        position = np.array(
            [x, y],
            dtype=float
        )

        # ====================================================
        # A. 找最近路径点与前视参考点
        # ====================================================

        nearest_index = (
            self.find_nearest_index(
                position
            )
        )

        lookahead_index = (
            self.find_lookahead_index(
                nearest_index
            )
        )

        reference_point = (
            self.path.points[
                lookahead_index
            ]
        )


        # ====================================================
        # B. 获取当前前视点处的贝塞尔切线
        #
        # 多段贝塞尔路径在初始化时已经为每个离散路径点
        # 计算了单位切向量。
        #
        # 因此这里不再关心当前属于第几段曲线，
        # 直接读取即可。
        # ====================================================

        tangent = (
            self.path.tangents[
                lookahead_index
            ]
        )


        # ====================================================
        # C. 剩余路径长度
        # ====================================================

        remaining_length = (
            self.path.total_length
            - self.path.arc_length[
                nearest_index
            ]
        )


        # ====================================================
        # D. 构造参考航向
        #
        # 贝塞尔曲线现在只提供：
        #   1. 前视点位置
        #   2. 前视点切线方向
        #
        # 不再提供速度/角速度前馈。
        # 因此参考速度全部设为 0。
        # ====================================================

        target_yaw = math.atan2(
            tangent[1],
            tangent[0]
        )

        reference_vx = 0.0
        reference_vy = 0.0
        reference_omega = 0.0


        # ====================================================
        # E. 当前状态与参考状态
        # ====================================================

        state = np.array([
            x,
            y,
            yaw,
            vx_world,
            vy_world,
            omega
        ], dtype=float)

        reference_state = np.array([
            reference_point[0],
            reference_point[1],
            target_yaw,
            reference_vx,
            reference_vy,
            reference_omega
        ], dtype=float)

        error = (
            state
            - reference_state
        )

        # yaw 必须单独做 ±pi 归一化
        error[2] = normalize_angle(
            yaw - target_yaw
        )


        # ====================================================
        # F. LQR 状态反馈
        #
        # U_feedback = -K e
        # ====================================================

        control_feedback = (
            -self.K @ error
        )


        # ====================================================
        # G. 纯 LQR 状态反馈
        #
        # 不再叠加贝塞尔速度/加速度/曲率前馈：
        #
        #     u = -K e
        #
        # u = [ax, ay, alpha]
        # ====================================================

        ax_cmd = float(
            control_feedback[0]
        )

        ay_cmd = float(
            control_feedback[1]
        )

        alpha_cmd = float(
            control_feedback[2]
        )


        # ====================================================
        # I. 加速度约束
        # ====================================================

        linear_accel = np.array([
            ax_cmd,
            ay_cmd
        ])

        accel_norm = np.linalg.norm(
            linear_accel
        )

        if accel_norm > MAX_LINEAR_ACCEL:

            linear_accel = (
                linear_accel
                / accel_norm
                * MAX_LINEAR_ACCEL
            )

        ax_cmd = float(
            linear_accel[0]
        )

        ay_cmd = float(
            linear_accel[1]
        )

        alpha_cmd = clamp(
            float(alpha_cmd),
            -MAX_ANGULAR_ACCEL,
            MAX_ANGULAR_ACCEL
        )


        # ====================================================
        # J. 加速度积分为下一时刻速度命令
        #
        # 当前底层 swerve_drive_solve() 接收的是速度，
        # 所以 LQR 的加速度控制量需要积分一层。
        # ====================================================

        world_vx_cmd = (
            vx_world
            + ax_cmd * dt
        )

        world_vy_cmd = (
            vy_world
            + ay_cmd * dt
        )

        omega_cmd = (
            omega
            + alpha_cmd * dt
        )


        # ====================================================
        # K. 速度约束
        # ====================================================

        world_velocity_cmd = np.array([
            world_vx_cmd,
            world_vy_cmd
        ])

        speed_cmd_norm = np.linalg.norm(
            world_velocity_cmd
        )

        if speed_cmd_norm > MAX_LINEAR_SPEED:

            world_velocity_cmd = (
                world_velocity_cmd
                / speed_cmd_norm
                * MAX_LINEAR_SPEED
            )

        world_vx_cmd = float(
            world_velocity_cmd[0]
        )

        world_vy_cmd = float(
            world_velocity_cmd[1]
        )

        omega_cmd = clamp(
            float(omega_cmd),
            -MAX_ANGULAR_SPEED,
            MAX_ANGULAR_SPEED
        )


        # ====================================================
        # L. 终点判断
        # ====================================================

        distance_to_end = float(
            np.linalg.norm(
                self.path.p3
                - position
            )
        )

        # 终点航向误差
        final_yaw_error = normalize_angle(
            yaw - target_yaw
        )

        # 完成条件：
        # 1. 已接近终点位置
        # 2. 路径进度已到末端
        # 3. 航向也已对准终点切线
        done = (
            distance_to_end < STOP_DISTANCE
            and remaining_length < 0.10
            and abs(final_yaw_error) < STOP_YAW_ERROR
        )

        if done:

            world_vx_cmd = 0.0
            world_vy_cmd = 0.0
            omega_cmd = 0.0

            ax_cmd = 0.0
            ay_cmd = 0.0
            alpha_cmd = 0.0


        return {
            "world_vx": world_vx_cmd,
            "world_vy": world_vy_cmd,
            "omega": omega_cmd,

            "target_yaw": float(
                target_yaw
            ),

            "nearest_index": nearest_index,
            "lookahead_index": lookahead_index,

            "distance_to_end": distance_to_end,
            "remaining_length": remaining_length,

            "reference_omega": float(
                reference_omega
            ),

            "final_yaw_error": float(
                final_yaw_error
            ),

            "error_x": float(
                error[0]
            ),

            "error_y": float(
                error[1]
            ),

            "error_yaw": float(
                error[2]
            ),

            "ax_cmd": float(
                ax_cmd
            ),

            "ay_cmd": float(
                ay_cmd
            ),

            "alpha_cmd": float(
                alpha_cmd
            ),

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
        # 这个舵轮的舵角零点偏移量，单位 rad
        base_offset=-0.9014,

        # 这个舵轮的舵角方向是否需要反向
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

        #平方和开根号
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
            # 三次余弦补偿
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

        # else:
        #     # ----------------------------------------------------
        #     # 不使用 X-lock：
        #     # 停车时保持当前舵角，只让轮子停止。
        #     # ----------------------------------------------------
        #     steer_target = current_steer
        #     wheel_target_speed = 0.0


        #使用x-lock
        else:
            target_home_angle = math.atan2(
                0.0 - module.y,
                0.0 - module.x
            )

            home_angle = (
                target_home_angle - module.base_offset
            ) * module.steer_dir

            delta = normalize_angle(
                home_angle - current_steer
            )


            # X-lock 同样采用最短转角
            if delta > math.pi / 2.0:

                delta -= math.pi

            elif delta < -math.pi / 2.0:

                delta += math.pi


            steer_target = current_steer + delta

            wheel_target_speed = 0.0


        #速度限幅
        wheel_target_speed = float(
            np.clip(
                wheel_target_speed,
                -60.0,
                60.0
            )
        )

        #控制指令下发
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



# ============================================================
# 顶视跟随相机
# ============================================================

# 是否开启底盘俯视跟随
top_view_mode = False

# 用于检测 T 键是否是“刚刚按下”
last_t_state = False

# 俯视相机高度 / 缩放距离
TOP_VIEW_DISTANCE = 2.0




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

def update_top_view_camera(data):
    """
    底盘正上方俯视跟随。

    相机始终盯着 base_link 当前世界坐标位置。
    """

    global camera


    # --------------------------------------------------------
    # base_link 使用 freejoint
    #
    # qpos:
    #
    # 0 -> x
    # 1 -> y
    # 2 -> z
    # --------------------------------------------------------

    base_x = float(data.qpos[0])
    base_y = float(data.qpos[1])
    base_z = float(data.qpos[2])


    # --------------------------------------------------------
    # 使用 FREE camera
    #
    # 我们自己每帧修改 lookat，
    # 从而让相机跟着底盘移动。
    # --------------------------------------------------------

    camera.type = mujoco.mjtCamera.mjCAMERA_FREE


    # --------------------------------------------------------
    # 相机始终盯着底盘中心
    # --------------------------------------------------------

    camera.lookat[:] = [
        base_x,
        base_y,
        base_z
    ]


    # --------------------------------------------------------
    # 完全垂直俯视
    #
    # elevation = -90°
    # --------------------------------------------------------

    camera.elevation = -90.0


    # --------------------------------------------------------
    # 当前保持世界坐标系方向不旋转
    #
    # 即：
    # 底盘旋转时，画面不会跟着底盘旋转。
    # --------------------------------------------------------

    camera.azimuth = 90.0


    # --------------------------------------------------------
    # 相机距离
    #
    # 数值越大，看到的区域越大。
    # --------------------------------------------------------

    camera.distance = TOP_VIEW_DISTANCE


    
def mouse_move_callback(window, xpos, ypos):

    global last_mouse_x
    global last_mouse_y

    # --------------------------------------------------------
    # 俯视跟随模式下禁止鼠标拖动改变相机姿态
    #
    # 否则鼠标刚转动相机，下一帧又会被强制恢复俯视，
    # 视觉上会产生跳动。
    # --------------------------------------------------------
    if top_view_mode:
        return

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

    global TOP_VIEW_DISTANCE

    # --------------------------------------------------------
    # 俯视跟随模式：
    # 滚轮直接调整俯视观察距离
    # --------------------------------------------------------
    if top_view_mode:

        # 向上滚：拉近
        # 向下滚：拉远
        TOP_VIEW_DISTANCE -= 0.20 * yoffset

        TOP_VIEW_DISTANCE = clamp(
            TOP_VIEW_DISTANCE,
            0.6,
            10.0
        )

        return

    # --------------------------------------------------------
    # 普通自由视角：
    # 保持原来的 MuJoCo 缩放方式
    # --------------------------------------------------------
    mujoco.mjv_moveCamera(
        model,
        mujoco.mjtMouse.mjMOUSE_ZOOM,
        0.0,
        -0.05 * yoffset,
        camera
    )


# ============================================================
# 11. MuJoCo 轨迹可视化
# ============================================================

def add_line_to_scene(
    scene,
    p1,
    p2,
    rgba,
    width=3.0
):
    """
    在当前 mjvScene 中加入一条装饰线段。

    注意：
    mjv_updateScene() 每一帧都会重建 scene，
    因此这个函数必须在 mjv_updateScene() 之后调用。
    """

    if scene.ngeom >= scene.maxgeom:
        return

    geom = scene.geoms[scene.ngeom]

    # 先初始化这个可视化 geom
    mujoco.mjv_initGeom(
        geom,
        type=mujoco.mjtGeom.mjGEOM_LINE,
        size=np.zeros(3),
        pos=np.zeros(3),
        mat=np.eye(3).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32)
    )

    # 把 geom 变成连接 p1 -> p2 的线段
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_LINE,
        width,
        np.asarray(p1, dtype=float),
        np.asarray(p2, dtype=float)
    )

    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def add_sphere_to_scene(
    scene,
    position,
    radius,
    rgba
):
    """
    加一个仅用于显示的球形标记。
    """

    if scene.ngeom >= scene.maxgeom:
        return

    geom = scene.geoms[scene.ngeom]

    mujoco.mjv_initGeom(
        geom,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=np.asarray(position, dtype=float),
        mat=np.eye(3).reshape(-1),
        rgba=np.asarray(rgba, dtype=np.float32)
    )

    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def draw_bezier_path(scene, path):
    """
    画目标贝塞尔路径。

    目标路径使用黄色线段。
    """

    points = path.points

    for i in range(
        0,
        len(points) - PATH_DRAW_STRIDE,
        PATH_DRAW_STRIDE
    ):
        p1 = [
            points[i][0],
            points[i][1],
            TRAJECTORY_Z
        ]

        p2_index = min(
            i + PATH_DRAW_STRIDE,
            len(points) - 1
        )

        p2 = [
            points[p2_index][0],
            points[p2_index][1],
            TRAJECTORY_Z
        ]

        add_line_to_scene(
            scene,
            p1,
            p2,
            rgba=[1.0, 0.85, 0.1, 1.0],
            width=3.0
        )

    # --------------------------------------------------------
    # 显示用户定义的中间路径坐标点
    # --------------------------------------------------------

    for waypoint in path.waypoints[1:-1]:

        add_sphere_to_scene(
            scene,
            [
                waypoint[0],
                waypoint[1],
                TRAJECTORY_Z + 0.015
            ],
            radius=0.025,
            rgba=[0.1, 0.9, 1.0, 1.0]
        )


    # 起点
    add_sphere_to_scene(
        scene,
        [
            path.p0[0],
            path.p0[1],
            TRAJECTORY_Z + 0.01
        ],
        radius=0.035,
        rgba=[0.1, 1.0, 0.1, 1.0]
    )

    # 终点
    add_sphere_to_scene(
        scene,
        [
            path.p3[0],
            path.p3[1],
            TRAJECTORY_Z + 0.01
        ],
        radius=0.045,
        rgba=[1.0, 0.15, 0.15, 1.0]
    )


def draw_actual_trace(scene, actual_trace):
    """
    画底盘真正走过的轨迹。

    实际轨迹使用红色。
    """

    if len(actual_trace) < 2:
        return

    for i in range(len(actual_trace) - 1):

        p1 = [
            actual_trace[i][0],
            actual_trace[i][1],
            TRAJECTORY_Z + 0.005
        ]

        p2 = [
            actual_trace[i + 1][0],
            actual_trace[i + 1][1],
            TRAJECTORY_Z + 0.005
        ]

        add_line_to_scene(
            scene,
            p1,
            p2,
            rgba=[1.0, 0.1, 0.1, 1.0],
            width=4.0
        )


def draw_tracker_markers(
    scene,
    path,
    tracker_result
):
    """
    显示路径跟踪器当前使用的关键点：

    蓝色球：
        前视点

    紫色球：
        当前最近路径点
    """

    if tracker_result is None:
        return

    nearest_index = tracker_result.get(
        "nearest_index",
        None
    )

    lookahead_index = tracker_result.get(
        "lookahead_index",
        None
    )

    if nearest_index is not None:

        p = path.points[nearest_index]

        add_sphere_to_scene(
            scene,
            [
                p[0],
                p[1],
                TRAJECTORY_Z + 0.025
            ],
            radius=0.025,
            rgba=[0.8, 0.1, 1.0, 1.0]
        )

    if lookahead_index is not None:

        p = path.points[lookahead_index]

        add_sphere_to_scene(
            scene,
            [
                p[0],
                p[1],
                TRAJECTORY_Z + 0.03
            ],
            radius=0.035,
            rgba=[0.0, 0.6, 1.0, 1.0]
        )


# ============================================================
# 12. 根据任意坐标点创建多段贝塞尔路径
# ============================================================

def create_bezier_path(data):

    x, y, _ = get_base_pose(
        data
    )

    robot_start = np.array(
        [x, y],
        dtype=float
    )

    waypoints = np.asarray(
        BEZIER_WAYPOINTS,
        dtype=float
    ).copy()

    mode = (
        PATH_COORDINATE_MODE
        .strip()
        .lower()
    )

    if mode == "relative":

        waypoints = (
            waypoints
            + robot_start
        )

    elif mode == "absolute":

        pass

    else:

        raise ValueError(
            "PATH_COORDINATE_MODE 只能是 "
            "'absolute' 或 'relative'"
        )

    path = BezierPath(
        waypoints=waypoints,
        samples_per_segment=(
            BEZIER_SAMPLES_PER_SEGMENT
        ),
        smoothness=BEZIER_SMOOTHNESS
    )

    print()
    print(
        "============== Multi Bezier Path =============="
    )

    print(
        f"坐标模式：{PATH_COORDINATE_MODE}"
    )

    print(
        f"路径点数量：{len(path.waypoints)}"
    )

    for i, p in enumerate(
        path.waypoints
    ):

        print(
            f"P{i:02d} = "
            f"({p[0]:.3f}, {p[1]:.3f})"
        )

    print(
        f"贝塞尔段数：{len(path.segments)}"
    )

    print(
        f"离散采样点数：{len(path.points)}"
    )

    print(
        f"路径总长度 ≈ "
        f"{path.total_length:.3f} m"
    )

    start_distance = float(
        np.linalg.norm(
            robot_start
            - path.p0
        )
    )

    if start_distance > 0.10:

        print(
            "注意：机器人当前位置与路径第一个点相距 "
            f"{start_distance:.3f} m"
        )

    print(
        "================================================="
    )
    print()

    return path


# ============================================================
# 13. 主程序
# ============================================================

def main():

    global model
    global scene
    global camera

    global top_view_mode
    global last_t_state

    # --------------------------------------------------------
    # GLFW
    # --------------------------------------------------------
    if not glfw.init():
        raise RuntimeError("GLFW 初始化失败")

    window = glfw.create_window(
        1280,
        720,
        "Swerve Chassis - Pure LQR Multi-Bezier Tracking",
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
    path = create_bezier_path(data)
    tracker = LQRBezierTracker(path)

    # --------------------------------------------------------
    # 实际轨迹缓存
    #
    # 这里记录 base_link 在世界坐标系中真正走过的位置。
    # --------------------------------------------------------
    start_x, start_y, _ = get_base_pose(data)

    actual_trace = [
        np.array([start_x, start_y], dtype=float)
    ]

    # 保存最近一次 tracker.update() 的结果，
    # 用于在画面上显示最近点和前视点。
    last_tracker_result = None

    # 当前真正输出给底盘的速度，用于加速度限制
    current_vx_cmd = 0.0
    current_vy_cmd = 0.0
    current_omega_cmd = 0.0

    # --------------------------------------------------------
    # LQR 需要底盘速度状态。
    #
    # 这里直接通过世界坐标位姿的有限差分计算：
    #     vx, vy, omega
    #
    # 再做一个很轻的低通滤波。
    # --------------------------------------------------------

    _, _, start_yaw = get_base_pose(data)

    prev_pose_x = start_x
    prev_pose_y = start_y
    prev_pose_yaw = start_yaw
    prev_pose_time = float(data.time)

    measured_vx_world = 0.0
    measured_vy_world = 0.0
    measured_omega = 0.0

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

    camera.distance = max(
        4.0,
        path.extent * 1.4
    )

    camera.azimuth = 90
    camera.elevation = -45

    # 自动对准整条自定义路径中心
    camera.lookat[:] = [
        path.center[0],
        path.center[1],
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
    print("纯 LQR 多段 Bezier 路径跟踪已启动")
    print("R    : 重置模型并重新生成多段贝塞尔路径")
    print("T    : 切换 底盘顶部俯视跟随 / 自由视角")
    print("滚轮 : 俯视模式下调整观察范围")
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

            path = create_bezier_path(data)
            tracker = LQRBezierTracker(path)

            reset_x, reset_y, _ = get_base_pose(data)

            actual_trace = [
                np.array(
                    [reset_x, reset_y],
                    dtype=float
                )
            ]

            last_tracker_result = None

            current_vx_cmd = 0.0
            current_vy_cmd = 0.0
            current_omega_cmd = 0.0

            _, _, reset_yaw = get_base_pose(data)

            prev_pose_x = reset_x
            prev_pose_y = reset_y
            prev_pose_yaw = reset_yaw
            prev_pose_time = float(data.time)

            measured_vx_world = 0.0
            measured_vy_world = 0.0
            measured_omega = 0.0

            tracking_finished = False
            finish_printed = False

            print("机器人与贝塞尔路径已重置")

        last_r_state = current_r_state


        # ====================================================
        # T 键：切换顶部俯视跟随模式
        # ====================================================

        current_t_state = (
            glfw.get_key(
                window,
                glfw.KEY_T
            ) == glfw.PRESS
        )


        # 只在“刚按下 T”的瞬间切换一次，
        # 避免按住 T 时每帧反复开关。
        if current_t_state and not last_t_state:

            top_view_mode = not top_view_mode

            if top_view_mode:

                print(
                    "视角模式：底盘顶部俯视跟随"
                )

                # 刚进入模式时立即更新一次，
                # 避免等待到渲染阶段才跳转。
                update_top_view_camera(
                    data
                )

            else:

                print(
                    "视角模式：自由视角"
                )

                # 退出俯视后恢复一个适合观察底盘的默认视角。
                camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                camera.distance = 4.0
                camera.azimuth = 90.0
                camera.elevation = -45.0

                base_x = float(data.qpos[0])
                base_y = float(data.qpos[1])
                base_z = float(data.qpos[2])

                camera.lookat[:] = [
                    base_x,
                    base_y,
                    base_z
                ]


        last_t_state = current_t_state


        # ----------------------------------------------------
        # 当前底盘世界坐标
        # ----------------------------------------------------
        x, y, yaw = get_base_pose(data)

        # ====================================================
        # LQR 状态中的 vx / vy / omega 估计
        # ====================================================

        state_dt = (
            float(data.time)
            - prev_pose_time
        )

        if state_dt > 1e-6:

            raw_vx_world = (
                x - prev_pose_x
            ) / state_dt

            raw_vy_world = (
                y - prev_pose_y
            ) / state_dt

            raw_omega = (
                normalize_angle(
                    yaw - prev_pose_yaw
                )
                / state_dt
            )

            alpha_filter = (
                VELOCITY_FILTER_ALPHA
            )

            measured_vx_world = (
                alpha_filter
                * raw_vx_world
                + (1.0 - alpha_filter)
                * measured_vx_world
            )

            measured_vy_world = (
                alpha_filter
                * raw_vy_world
                + (1.0 - alpha_filter)
                * measured_vy_world
            )

            measured_omega = (
                alpha_filter
                * raw_omega
                + (1.0 - alpha_filter)
                * measured_omega
            )

            prev_pose_x = x
            prev_pose_y = y
            prev_pose_yaw = yaw
            prev_pose_time = float(
                data.time
            )

        else:

            state_dt = CONTROL_DT

        # ----------------------------------------------------
        # 记录底盘实际运动轨迹
        #
        # 只有移动超过一定距离才增加新点，
        # 防止每个 60Hz 帧都记录导致线段数量过多。
        # ----------------------------------------------------
        current_xy = np.array(
            [x, y],
            dtype=float
        )

        if np.linalg.norm(
            current_xy - actual_trace[-1]
        ) >= ACTUAL_TRACE_MIN_DISTANCE:

            actual_trace.append(
                current_xy.copy()
            )

            if len(actual_trace) > MAX_ACTUAL_TRACE_POINTS:

                actual_trace.pop(0)

        # ----------------------------------------------------
        # 贝塞尔跟踪器输出世界坐标速度
        # ----------------------------------------------------
        if not tracking_finished:

            result = tracker.update(
                x,
                y,
                yaw,
                measured_vx_world,
                measured_vy_world,
                measured_omega,
                state_dt
            )

            last_tracker_result = result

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
        # LQR 内部已经：
        #
        # 1. 对 ax / ay / alpha 做约束；
        # 2. 将加速度积分成速度；
        # 3. 对最终 vx / vy / omega 做限幅。
        #
        # 因此这里不再额外使用原来的 rate_limit，
        # 避免对 LQR 输出重复限速。
        # ----------------------------------------------------

        current_vx_cmd = (
            target_vx_body
        )

        current_vy_cmd = (
            target_vy_body
        )

        current_omega_cmd = (
            target_omega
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
                f"ex={result.get('error_x', 0.0):6.3f}  "
                f"ey={result.get('error_y', 0.0):6.3f}  "
                f"end={result['distance_to_end']:5.3f}  "
                f"yaw_err={math.degrees(result.get('final_yaw_error', 0.0)):6.2f} deg"
            )

        if tracking_finished and not finish_printed:
            print("\nLQR 贝塞尔路径跟踪完成。\n")
            finish_printed = True

        # 更新窗口标题，方便观察状态
        glfw.set_window_title(
            window,
            (
                "Swerve Pure LQR Multi-Bezier | "
                f"View={'TOP' if top_view_mode else 'FREE'} | "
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

        # ====================================================
        # 顶部俯视跟随模式
        #
        # 必须在 mjv_updateScene() 前更新 camera，
        # 这样本帧渲染时相机就会始终跟着底盘中心。
        # ====================================================

        if top_view_mode:

            update_top_view_camera(
                data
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

        # ====================================================
        # 自定义轨迹必须在 mjv_updateScene() 之后添加。
        #
        # 因为 mjv_updateScene() 会重新生成 scene，
        # 如果在它之前添加，刚画的线会被覆盖掉。
        # ====================================================

        # 黄色：目标贝塞尔曲线
        draw_bezier_path(
            scene,
            path
        )

        # 红色：机器人实际走过的轨迹
        draw_actual_trace(
            scene,
            actual_trace
        )

        # 紫色：最近路径点
        # 蓝色：前视点
        draw_tracker_markers(
            scene,
            path,
            last_tracker_result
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
# 14. 程序入口
# ============================================================

if __name__ == "__main__":
    main()