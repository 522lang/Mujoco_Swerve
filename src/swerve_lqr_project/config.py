import math
import numpy as np
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_MAP = "flat"
MAP_MODELS = {
    "flat": str(MODELS_DIR / "envir.xml"),
    "robocon2027": str(MODELS_DIR / "robocon2027.xml"),
}
MODEL_PATH = MAP_MODELS[DEFAULT_MAP]
MAP_DEFAULT_PATHS = {"flat": "platform", "robocon2027": "blue-storage"}

# 舵轮
WHEEL_RADIUS = 0.05
FRONT_WHEEL_X, REAR_WHEEL_X = 0.15261, -0.15261
LEFT_WHEEL_Y, RIGHT_WHEEL_Y = 0.20174, -0.20174
MIN_V_THRESHOLD = 0.001
WHEEL_SPEED_LIMIT = 60.0
STEER_BASE_OFFSET = -0.9014

# 路径
BEZIER_WAYPOINTS = np.array([
    # [0.0, 0.0],
    # [4.0, 0.0],
    # [4.0, 4.0],
    # [0.0, 4.0],
    # [0.0, 0.0],

    [0.0,0.0],

    [2.0,0.0],

    [3.5,0.2],

    [4.5,1.0],

    [4.0,2.8],

    [2.0,3.5],

    [0.0,2.0],

    [-1.0,0.0],
], dtype=float)

PATH_COORDINATE_MODE = "absolute"   # "absolute" / "relative"
BEZIER_SAMPLES_PER_SEGMENT = 120
BEZIER_SMOOTHNESS = 1.0
LOOKAHEAD_DISTANCE = 0.30

# ROBOCON 2027 蓝方地面通道，相对于启动点的坐标（m）
BLUE_STORAGE_WAYPOINTS = np.array([
    [0.0, 0.0], [1.0, -0.32], [4.8, -0.34], [8.8, -0.34], [10.0, -0.12],
])

# 闭合路径尺寸，相对于复位位置
ROUNDED_LOOP_SIZES = {"square": (4.0, 4.0), "rectangle": (3.5, 1.8)}
CIRCLE_RADIUS = 1.2

# 直角折线的路点，相对于复位位置
RIGHT_ANGLE_WAYPOINTS = {
    "sharp-square": [(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)],
    "zigzag": [(0, 0), (1.6, 0), (1.6, 1.3), (3.2, 1.3),
               (3.2, 0), (4.8, 0), (4.8, 1.3)],
}

# 自转路线的几何形状、参考时长（秒）和各等时节点的累计圈数
SPIN_PATHS = {
    "spin-circle": ("circle", 12.0, (0, 3)),
    "spin-straight": ("straight", 14.0, (0, 1, 0, 1, 0)),
}
SPIN_STRAIGHT_LENGTH = 5.0

# LQR
CONTROL_DT = 1.0 / 60.0
MAX_LINEAR_SPEED = 50.0
MAX_ANGULAR_SPEED = 50.0
MAX_LINEAR_ACCEL = 100.0
MAX_ANGULAR_ACCEL = 100.0
STOP_DISTANCE = 0.01
STOP_YAW_ERROR = math.radians(3.0)

LQR_Q = np.diag([8000.0, 10000.0, 8000.0, 200.0, 10.0, 0.0])
LQR_R = np.diag([1.5, 1.5, 0.8])

VELOCITY_FILTER_ALPHA = 0.40

#速度
TARGET_SPEED = 2.5
SLOW_DOWN_DISTANCE = 1.0 # 接近终点前该距离内开始减速，到终点降为 0

# P188 MPC
P188_CONTROL_DT = 0.02
P188_HORIZON = 6
P188_MAX_ITERATIONS = 3
P188_STEER_RATE = 5.0 * math.pi
P188_STEER_RATE_MARGIN = 0.65  # 给 MuJoCo 舵向位置伺服留出动态余量
P188_WHEEL_SPEED = min(5.0, WHEEL_RADIUS * WHEEL_SPEED_LIMIT)
P188_Q = np.array([30.0, 30.0, 4.0])
P188_R = np.full(3, 0.3)
P188_PROXIMAL_WEIGHT = 0.05
P188_PATH_SPEED = 2.5
P188_STOP_DISTANCE = 0.025
P188_STOP_SPEED = 0.10
P188_PAPER_DURATION = 4.0
P188_PAPER_POINTS = np.array([
    [0.0, 0.0], [0.75, 0.25], [0.25, 0.75], [1.25, -1.0], [1.0, 0.0]
])

# 可视化
VIEWER_MAX_CATCH_UP = 0.25  # 单帧最多补跑的仿真秒数
TRAJECTORY_Z = 0.015
ACTUAL_TRACE_MIN_DISTANCE = 0.02
MAX_ACTUAL_TRACE_POINTS = 10000
PATH_DRAW_STRIDE = 4
TOP_VIEW_DISTANCE = 2.0
