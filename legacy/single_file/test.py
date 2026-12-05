import time
import math

import mujoco
import mujoco.viewer


# ==========================
# 1. 加载模型
# ==========================

model = mujoco.MjModel.from_xml_path("envir.xml")

data = mujoco.MjData(model)



print("模型加载成功")


# ==========================
# 3. 打开 Viewer
# ==========================

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():



        mujoco.mj_step(model, data)


        # --------------------------
        # 更新显示
        # --------------------------

        viewer.sync()


        # 仿真实时运行
        time.sleep(model.opt.timestep)















