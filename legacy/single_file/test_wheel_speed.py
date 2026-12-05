import mujoco
import time


# =========================
# 加载模型
# =========================

model = mujoco.MjModel.from_xml_path(
    "robot_test.xml"
)

data = mujoco.MjData(model)


# =========================
# 名称
# =========================

wheel_actuators = [
    "EN_wheel_act",
    "WN_wheel_act",
    "WS_wheel_act",
    "ES_wheel_act",
]


wheel_joints = [
    "EN_wheel",
    "WN_wheel",
    "WS_wheel",
    "ES_wheel",
]


# 获取 actuator id

act_ids = []

for name in wheel_actuators:
    aid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name
    )

    act_ids.append(aid)


# 获取 joint id

joint_ids = []

for name in wheel_joints:
    jid = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )

    joint_ids.append(jid)



print("actuator id:")
print(act_ids)

print("joint id:")
print(joint_ids)



# =========================
# 设置目标速度
# =========================

target_speed = 24.0   # rad/s


for aid in act_ids:
    data.ctrl[aid] = target_speed



print("\n开始测试...\n")



# =========================
# 仿真
# =========================

for step in range(5000):

    mujoco.mj_step(
        model,
        data
    )


    # 每500步打印一次

    if step % 500 == 0:

        print(
            "time:",
            data.time
        )


        for i,jid in enumerate(joint_ids):

            # 获取joint对应自由度位置

            dof = model.jnt_dofadr[jid]

            speed = data.qvel[dof]


            print(
                wheel_joints[i],
                "target:",
                target_speed,
                "actual:",
                speed
            )


        print("----------------")


    time.sleep(model.opt.timestep)