# Swerve LQR Multi-Bezier

从原单文件 MuJoCo 舵轮 LQR 程序拆分得到。

## 文件

- `config.py`：参数、路径点
- `bezier_path.py`：多段三次贝塞尔路径
- `lqr_controller.py`：LQR 跟踪器
- `robot.py`：底盘位姿、速度估计、坐标变换
- `swerve.py`：四舵轮逆运动学与执行器指令
- `view.py`：相机和轨迹可视化
- `main.py`：主循环

## 使用

把你现有的 `envir.xml` 放在本目录，然后：

```bash
pip install -r requirements.txt
python main.py
```

按键：

- `R`：重置
- `T`：顶部俯视 / 自由视角
- `ESC`：退出

路径点和 LQR 参数统一在 `config.py` 修改。
