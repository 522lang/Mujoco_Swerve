import math
import time

import glfw
import mujoco
import numpy as np


# ============================================================
# 1. 模型路径与底盘参数
# ============================================================

MODEL_PATH = "envir.xml"


# ------------------------------------------------------------
# 轮胎半径
#
# 这里沿用你原 C 程序中的 0.04225 m。
#
# 注意：
# 如果你使用我刚才重构的 XML，而 XML 里面：
#
#     <geom type="cylinder" size="0.05 0.025"/>
#
# 那么最好把 XML 里的 0.05 也改成 0.04225，
# 保证动力学模型和运动学计算使用同一个轮胎半径。
# ------------------------------------------------------------
WHEEL_RADIUS = 0.05


# ------------------------------------------------------------
# 四个舵轮相对于 base_link 原点的位置
#
# X+：车头方向
# Y+：车体左侧
#
# 注意：
# 这里严格按照你现在 XML 的坐标：
#
# 前轮 x = +0.15261
# 后轮 x = -0.15261
#
# ------------------------------------------------------------
FRONT_WHEEL_X = 0.15261
REAR_WHEEL_X = -0.15261

LEFT_WHEEL_Y = 0.20174
RIGHT_WHEEL_Y = -0.20174


# ------------------------------------------------------------
# 手动控制速度
# ------------------------------------------------------------

FORWARD_SPEED = 2.0       # W 前进速度 m/s
BACKWARD_SPEED = -2.0     # S 后退速度 m/s

LEFT_SPEED = 2.0          # A 左移速度 m/s
RIGHT_SPEED = -2.0        # D 右移速度 m/s

CCW_SPEED = 0.5           # Q 逆时针 rad/s
CW_SPEED = -0.5           # E 顺时针 rad/s


# 判断底盘是否停车
MIN_V_THRESHOLD = 0.001


# ============================================================
# 2. 角度归一化
# ============================================================

def normalize_angle(angle):

    return math.atan2(math.sin(angle), math.cos(angle))


# ============================================================
# 3. 舵轮模块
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

        # 舵轮相对于底盘中心的位置
        self.x = x
        self.y = y

        # STL / 舵轮机构本身的安装角补偿
        #
        # 这个值沿用你原 C 程序：
        #
        #     -0.9014 rad
        #
        self.base_offset = base_offset

        # 舵向电机方向
        self.steer_dir = steer_dir

        # 驱动轮方向
        self.wheel_dir = wheel_dir

        # MuJoCo ID
        self.steer_actuator_id = -1
        self.wheel_actuator_id = -1

        # 舵向关节 qpos 地址
        self.steer_qpos_adr = -1


# ============================================================
# 4. 四个舵轮定义
# ============================================================

modules = [

    # 右前 EN
    SwerveModule(
        "EN",
        FRONT_WHEEL_X,
        RIGHT_WHEEL_Y
    ),

    # 左前 WN
    SwerveModule(
        "WN",
        FRONT_WHEEL_X,
        LEFT_WHEEL_Y
    ),

    # 左后 WS
    SwerveModule(
        "WS",
        REAR_WHEEL_X,
        LEFT_WHEEL_Y
    ),

    # 右后 ES
    SwerveModule(
        "ES",
        REAR_WHEEL_X,
        RIGHT_WHEEL_Y
    ),
]


# ============================================================
# 5. 获取 MuJoCo ID
# ============================================================

def initialize_swerve_ids(model):

    for module in modules:

        # --------------------------------------------
        # actuator 名称
        # --------------------------------------------

        steer_act_name = f"{module.name}_steer_act"
        wheel_act_name = f"{module.name}_wheel_act"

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


        # --------------------------------------------
        # steer joint 名称
        # --------------------------------------------

        steer_joint_name = f"{module.name}_steer"

        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            steer_joint_name
        )


        if joint_id >= 0:

            # 获取该 joint 在 data.qpos 中的位置
            module.steer_qpos_adr = model.jnt_qposadr[joint_id]


        # --------------------------------------------
        # 检查
        # --------------------------------------------

        print(
            f"{module.name}: "
            f"steer_act={module.steer_actuator_id}, "
            f"wheel_act={module.wheel_actuator_id}, "
            f"steer_qpos={module.steer_qpos_adr}"
        )


# ============================================================
# 6. 舵轮逆运动学
# ============================================================

def swerve_drive_solve(model, data, vx_cmd, vy_cmd, omega_cmd):
    """
    输入：

        vx_cmd
            车体坐标系 X 方向速度 m/s

        vy_cmd
            车体坐标系 Y 方向速度 m/s

        omega_cmd
            车体绕 Z 轴角速度 rad/s


    输出：

        四个目标舵角
        四个目标轮速


    每个轮子的速度：

        vx_i = vx - omega * y_i

        vy_i = vy + omega * x_i


    然后：

        wheel_angle = atan2(vy_i, vx_i)

        wheel_speed =
            sqrt(vx_i² + vy_i²) / wheel_radius
    """


    # --------------------------------------------------------
    # 计算四个轮子几何中心
    #
    # 理论上现在就是 (0, 0)
    # --------------------------------------------------------

    cg_x = (FRONT_WHEEL_X + REAR_WHEEL_X) / 2.0
    cg_y = (LEFT_WHEEL_Y + RIGHT_WHEEL_Y) / 2.0


    for module in modules:

        # ====================================================
        # A. 计算该轮目标速度矢量
        # ====================================================

        wheel_vx = vx_cmd - omega_cmd * module.y

        wheel_vy = vy_cmd + omega_cmd * module.x


        # 轮子线速度
        wheel_linear_speed = math.hypot(
            wheel_vx,
            wheel_vy
        )


        # ====================================================
        # B. 获取当前舵角
        # ====================================================

        current_steer = float(
            data.qpos[module.steer_qpos_adr]
        )


        # ====================================================
        # C. 底盘正在运动
        # ====================================================

        if wheel_linear_speed > MIN_V_THRESHOLD:

            # ------------------------------------------------
            # 目标轮子方向
            # ------------------------------------------------

            raw_target = math.atan2(
                wheel_vy,
                wheel_vx
            )


            # ------------------------------------------------
            # 考虑舵轮机构机械安装角
            # ------------------------------------------------

            target_angle = (
                raw_target - module.base_offset
            ) * module.steer_dir


            # ------------------------------------------------
            # 求目标角与当前角之间的最短角差
            # ------------------------------------------------

            delta = normalize_angle(
                target_angle - current_steer
            )


            # 正常情况下轮子正转
            drive_mult = 1.0


            # =================================================
            # 舵轮核心优化：
            #
            # 如果需要旋转超过 90°，
            # 不让舵轮继续旋转。
            #
            # 而是：
            #
            #     舵轮反转 180°
            #           +
            #     驱动轮速度反向
            #
            # 例如：
            #
            # 目标 = 170°
            #
            # 不转：
            #
            #     +170°
            #
            # 而转：
            #
            #     -10°
            #
            # 同时轮速反向。
            # =================================================

            if delta > math.pi / 2.0:

                delta -= math.pi

                drive_mult = -1.0


            elif delta < -math.pi / 2.0:

                delta += math.pi

                drive_mult = -1.0


            # ------------------------------------------------
            # 最终目标舵角
            #
            # 注意这里故意不 normalize。
            #
            # current + delta 是连续角目标，
            # 可以避免 ±pi 附近突然跳变。
            # ------------------------------------------------

            steer_target = current_steer + delta


            # ------------------------------------------------
            # 线速度 -> 轮子角速度
            #
            # v = omega * r
            #
            # 所以：
            #
            # omega = v / r
            # ------------------------------------------------
            err = math.cos(delta) 

            wheel_target_speed = (
                wheel_linear_speed / WHEEL_RADIUS * err * err * err
            )

            wheel_target_speed *= module.wheel_dir

            wheel_target_speed *= drive_mult


        # ====================================================
        # D. 底盘停车
        # ====================================================

        else:

            # ------------------------------------------------
            # 四轮指向机器人中心
            #
            # 形成 X-lock。
            #
            #     \   /
            #      \ /
            #      / \
            #     /   \
            #
            # 可以提高停车后的抗外力能力。
            # ------------------------------------------------

            raw_home_angle = math.atan2(
                cg_y - module.y,
                cg_x - module.x
            )


            home_angle = (
                raw_home_angle - module.base_offset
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


        # ====================================================
        # E. 轮速限幅
        # ====================================================

        wheel_target_speed = np.clip(
            wheel_target_speed,
            -60.0,
            60.0
        )


        # ====================================================
        # F. 输出给 MuJoCo actuator
        # ====================================================

        if module.steer_actuator_id >= 0:

            data.ctrl[
                module.steer_actuator_id
            ] = steer_target


        if module.wheel_actuator_id >= 0:

            data.ctrl[
                module.wheel_actuator_id
            ] = wheel_target_speed


# ============================================================
# 7. 键盘输入
# ============================================================

def get_manual_command(window):
    """
    手动控制：

        W：前进
        S：后退

        A：左移
        D：右移

        Q：逆时针
        E：顺时针
    """

    vx_cmd = 0.0
    vy_cmd = 0.0
    omega_cmd = 0.0


    # --------------------------------------------------------
    # 前后
    # --------------------------------------------------------

    if glfw.get_key(window, glfw.KEY_W) == glfw.PRESS:

        vx_cmd += FORWARD_SPEED


    if glfw.get_key(window, glfw.KEY_S) == glfw.PRESS:

        vx_cmd += BACKWARD_SPEED


    # --------------------------------------------------------
    # 左右
    # --------------------------------------------------------

    if glfw.get_key(window, glfw.KEY_A) == glfw.PRESS:

        vy_cmd += LEFT_SPEED


    if glfw.get_key(window, glfw.KEY_D) == glfw.PRESS:

        vy_cmd += RIGHT_SPEED


    # --------------------------------------------------------
    # 原地旋转
    # --------------------------------------------------------

    if glfw.get_key(window, glfw.KEY_Q) == glfw.PRESS:

        omega_cmd += CCW_SPEED


    if glfw.get_key(window, glfw.KEY_E) == glfw.PRESS:

        omega_cmd += CW_SPEED


    return vx_cmd, vy_cmd, omega_cmd


# ============================================================
# 8. MuJoCo 相机控制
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
        )
        == glfw.PRESS
    )

    button_middle = (
        glfw.get_mouse_button(
            window,
            glfw.MOUSE_BUTTON_MIDDLE
        )
        == glfw.PRESS
    )

    button_right = (
        glfw.get_mouse_button(
            window,
            glfw.MOUSE_BUTTON_RIGHT
        )
        == glfw.PRESS
    )


    last_mouse_x, last_mouse_y = glfw.get_cursor_pos(
        window
    )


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


    width, height = glfw.get_window_size(window)


    if height <= 0:
        return


    shift_pressed = (

        glfw.get_key(
            window,
            glfw.KEY_LEFT_SHIFT
        )
        == glfw.PRESS

        or

        glfw.get_key(
            window,
            glfw.KEY_RIGHT_SHIFT
        )
        == glfw.PRESS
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
        0,
        -0.05 * yoffset,
        camera
    )


# ============================================================
# 9. 主程序
# ============================================================

def main():

    global model
    global scene
    global camera


    # ========================================================
    # GLFW 初始化
    # ========================================================

    if not glfw.init():

        raise RuntimeError(
            "GLFW 初始化失败"
        )


    window = glfw.create_window(
        1280,
        720,
        "4-Wheel Swerve Chassis - Manual Control",
        None,
        None
    )


    if window is None:

        glfw.terminate()

        raise RuntimeError(
            "无法创建 GLFW 窗口"
        )


    glfw.make_context_current(window)

    glfw.swap_interval(1)


    # ========================================================
    # 加载 MuJoCo XML
    # ========================================================

    print(
        f"\n正在加载模型：{MODEL_PATH}"
    )


    model = mujoco.MjModel.from_xml_path(
        MODEL_PATH
    )


    data = mujoco.MjData(model)


    # 完成一次正向计算
    mujoco.mj_forward(
        model,
        data
    )


    # ========================================================
    # 获取四轮 ID
    # ========================================================

    initialize_swerve_ids(
        model
    )


    # ========================================================
    # 检查 steer actuator 的 ctrlrange
    # ========================================================

    for module in modules:

        aid = module.steer_actuator_id

        if aid < 0:
            continue

        low = model.actuator_ctrlrange[aid][0]
        high = model.actuator_ctrlrange[aid][1]

        if high - low <= 2.0 * math.pi + 0.01:

            print(
                f"\n⚠ {module.name}_steer_act "
                f"ctrlrange = [{low:.3f}, {high:.3f}]"
            )

            print(
                "连续舵轮建议把 XML 的 steer actuator "
                "ctrlrange 改大，例如 -100 100，"
                "否则 ±π 边界附近可能出现目标角被截断。\n"
            )


    # ========================================================
    # 创建相机 / 场景 / 渲染器
    # ========================================================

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


    # 相机初始位置
    camera.distance = 2.0

    camera.azimuth = 90

    camera.elevation = -30

    camera.lookat[:] = [
        0.0,
        0.0,
        0.15
    ]


    # ========================================================
    # 注册鼠标回调
    # ========================================================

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


    # ========================================================
    # home keyframe
    # ========================================================

    home_key_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_KEY,
        "home"
    )


    # 用于检测 R 按键的上升沿
    last_r_state = False


    # ========================================================
    # 控制说明
    # ========================================================

    print()
    print("=" * 60)

    print("4-Wheel Swerve 手动控制")

    print()
    print("W : 前进")
    print("S : 后退")
    print("A : 左移")
    print("D : 右移")
    print("Q : 逆时针旋转")
    print("E : 顺时针旋转")
    print()
    print("R : 重置机器人")
    print("ESC : 退出")
    print()
    print("松开所有按键：进入 X-lock")

    print("=" * 60)
    print()


    # ========================================================
    # 主循环
    # ========================================================

    while not glfw.window_should_close(window):


        # ----------------------------------------------------
        # ESC 退出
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
            )
            == glfw.PRESS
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


            print("机器人已重置")


        last_r_state = current_r_state


        # ----------------------------------------------------
        # 读取键盘指令
        # ----------------------------------------------------

        vx_cmd, vy_cmd, omega_cmd = (
            get_manual_command(window)
        )


        # ----------------------------------------------------
        # 舵轮逆运动学
        # ----------------------------------------------------

        swerve_drive_solve(
            model,
            data,
            vx_cmd,
            vy_cmd,
            omega_cmd
        )


        # ====================================================
        # 模拟约 1 / 60 秒
        #
        # XML timestep = 0.001
        #
        # 所以每一帧大约执行 16~17 次 physics step。
        # ====================================================

        sim_start = data.time


        while (
            data.time - sim_start
            < 1.0 / 60.0
        ):

            mujoco.mj_step(
                model,
                data
            )


        # ====================================================
        # 渲染
        # ====================================================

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


    # ========================================================
    # 退出
    # ========================================================

    glfw.terminate()


# ============================================================
# 10. 程序入口
# ============================================================

if __name__ == "__main__":

    main()