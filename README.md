# MuJoCo 舵轮底盘仿真平台使用指南

主仿真位于 `src/swerve_lqr_project/`，按职责分为以下目录。

| 目录 | 内容 |
| --- | --- |
| `models/` | 平地和 ROBOCON 2027 场景、机器人 XML、贴图与网格 |
| `paths/` | Bézier 路径采样、路线预设、按时间生成的弧长和朝向参考 |
| `controllers/` | LQR 和 P188 论文（MPC）控制器 |
| `kinematics/` | 舵轮速度和舵角解算、MuJoCo 执行器映射电机、车身状态读取 也就是创建一个虚拟底盘|
| `simulation/` | 命令行、仿真循环、GLFW 窗口、轨迹绘制和 C 数值对照程序 仿真程序入口|

`config.py` 可以设置路线尺寸、控制参数和显示选项。
`legacy/` 早期项目，架构较杂乱，故遗弃

## 运行仿真前准备

首先进入项目根目录
```bash
python -m venv .venv //创建虚拟环境
python -m pip install -r src/swerve_lqr_project/requirements.txt //在虚拟环境中安装必需依赖
```

## 运行仿真
在项目根目录激活虚拟环境。终端提示符已经显示 `(.venv)` 时，说明已激活。
```bash
.\.venv\Scripts\Activate.ps1   //激活虚拟环境
```

### 在启动命令后添加参数

先写入口，再在后面依次加上「参数名、参数值」。以下两个命令是等价的

```bash
$env:OPENBLAS_NUM_THREADS = 1

python -m src.swerve_lqr_project --controller p188 --path square
python src/swerve_lqr_project/main.py --controller p188 --path square
```
`OPENBLAS_NUM_THREADS=1` 写在命令开头，给本次进程设置 OpenBLAS 线程数，可以降低小规模 P188 求解的多线程开销。

### 参数一览

| 参数 | 可用值 | 省略时的行为 |
| --- | --- | --- |
| `--controller` | `lqr` 或 `p188` | 使用 LQR |
| `--map` | `flat` 或 `robocon2027` | `flat` |
| `--path` | 下表中的路线名称 | `flat` 使用 `platform`，`robocon2027` 使用 `blue-storage` |
| `--headless SECONDS` | 大于零的有限仿真秒数，例如 `--headless 12.5` | 打开图形窗口 |
| `-h` 或 `--help` | 直接使用 | 显示帮助后退出 |

`--headless` 的数字表示**运行多少仿真秒**。达到指定时长后程序退出，并打印实际消耗的现实时间。窗口模式按现实时间推进仿真，终端中的 `t=` 是仿真时间，`wall=` 是启动或重置后的现实时间。窗口内按 `R` 重置、`T` 切换视角、`Esc` 退出。

### 路线名称

| `--path` | 参考路线 | 控制器 |
| --- | --- | --- |
| `platform` | `BEZIER_WAYPOINTS` 定义的多段 Bézier 路线 | LQR、P188 |
| `blue-storage` | ROBOCON 2027 蓝方启动区到储存区的地面路线 | LQR、P188 |
| `square` | 圆角正方形，跑一圈回到起点 | LQR、P188 |
| `rectangle` | 圆角长方形，跑一圈回到起点 | LQR、P188 |
| `circle` | 近似圆形，跑一圈回到起点 | LQR、P188 |
| `sharp-square` | 直角正方形，跑一圈回到起点 | LQR、P188 |
| `zigzag` | 连续五个 90° 弯，到另一端停车 | LQR、P188 |
| `paper` | 论文第 IV 节的四次 Bézier 曲线，车身随归一化弧长的平方转一圈 | P188 |
| `spin-circle` | 沿圆形跑一圈，同时车身同向自转三圈 | P188 |
| `spin-straight` | 沿直线行驶，同时车身正反交替自转四圈 | P188 |

选择 `paper`、`spin-circle` 或 `spin-straight` 时，需要同时加上 `--controller p188`。直角路线的参考线保留 90° 折点，车辆经过时可能切弯。路线尺寸、参考时长和 MPC 权重等数值在 [config.py](src/swerve_lqr_project/config.py) 中调整。

### ROBOCON 2027 场地

```powershell
python -m src.swerve_lqr_project --map robocon2027
python -m src.swerve_lqr_project --map robocon2027 --controller p188 --headless 9
```

地图沿用 Gazebo 的世界坐标，地面为 `Z=0`，`+Y` 为红方，`-Y` 为蓝方。底盘从蓝方启动区 `(-5.1, -4.4, 0.15)` m 出发，按 `R` 会复位底盘和规则图 6 的 12 个动态天空块。默认路线沿台阶与坡道外侧的地面通道行驶。其他 `--path` 预设按各自的路径点运行，可能经过场地障碍。

场景入口是 `models/robocon2027.xml`。场地尺寸、碰撞体和外观在 `models/robocon2027/field.xml`，天空块初始布局在 `models/robocon2027/sky_blocks.xml`。移植使用了上游完整碰撞版 Gazebo world、SDF 和 DAE。场地由南华大学衡山丌战队提供，经深圳职业技术大学 Techx 战队修改。[Gazebo 场地源码（2149b14）](https://github.com/walunt5/r2027_gazebo_model_copy/tree/2149b14a659bb6456a652bb87d400bba754b5e69/src/robocon_gazebo)

### 常用命令

```bash
# 使用默认的 LQR 和 platform 路线
python -m src.swerve_lqr_project

# 用 LQR 跟踪圆形路线
python -m src.swerve_lqr_project --path circle

# 用 P188 跟踪圆形自转路线，无窗口运行 16 仿真秒
OPENBLAS_NUM_THREADS=1 python -m src.swerve_lqr_project \
  --controller p188 --path spin-circle --headless 16

# 查看当前代码支持的参数
python -m src.swerve_lqr_project --help
```

命令太长时，Bash 可以用行尾的 `\` 续行。反斜杠后面直接换行，下一行继续写剩余参数。

## 在代码里添加新参数

两个入口都通过 Python 的 `argparse` 处理参数。以新增 `--log-interval` 为例，它控制无窗口模式每隔多少仿真秒打印一次状态。下面是扩展步骤。

1. 在 [simulation/cli.py](src/swerve_lqr_project/simulation/cli.py) 的 `main()` 中，放在 `args = parser.parse_args()` 前面。

   ```python
   parser.add_argument(
       "--log-interval",
       type=float,
       metavar="SECONDS",
       help="无窗口模式下打印状态的间隔，单位为仿真秒",
   )
   ```

   `type=float` 把输入转成浮点数。`metavar` 控制帮助里显示的值名。`argparse` 会把参数名里的连字符换成下划线，因此代码里用 `args.log_interval` 读取。省略参数时，它的值是 `None`。

2. 在解析参数之后、创建 `TrackingSimulation` 之前校验取值和使用条件。

   ```python
   log_interval = args.log_interval
   if log_interval is not None:
       if args.headless is None:
           parser.error("--log-interval requires --headless")
       if not math.isfinite(log_interval) or log_interval <= 0:
           parser.error("--log-interval requires a positive, finite duration")
   ```

3. 在 [simulation/runner.py](src/swerve_lqr_project/simulation/runner.py) 中把函数签名改为 `def run_headless(sim, duration, *, log_interval=0.5):`，并把循环里的 `if sim.data.time - last_print >= 0.5:` 改为 `if sim.data.time - last_print >= log_interval:`。回到 `cli.py`，把创建 `sim` 之后的运行分支替换成下面的代码。

   ```python
   if args.headless is None:
       run_viewer(sim)
   elif log_interval is None:
       run_headless(sim, args.headless)
   else:
       run_headless(sim, args.headless, log_interval=log_interval)
   ```

4. 保存代码后，先用 `--help` 确认新增参数，再试一个正常值和一个无效值。以下命令在完成上面三步后可用。

   ```bash
   python -m src.swerve_lqr_project --help
   python -m src.swerve_lqr_project --headless 3 --log-interval 1
   python -m src.swerve_lqr_project --headless 3 --log-interval 0
   ```

   正常值每隔约 1 仿真秒打印状态。最后一条应显示参数错误并退出。

## P188 MPC算法实现

- `controllers/p188_controller.py` 实现仓库根目录 [p188.pdf](p188.pdf) 的算法 1。用式 (3) 将底盘速度投影到各轮，以式 (15)–(17) 收缩相邻轮速向量的转角约束。SciPy SLSQP 求解每个凸二次约束子问题。每轮校验可行性和代价，执行可行序列的首个速度，后续速度移位用于下一个控制周期。
- 预测从实测车身位姿开始，以上一拍可行指令作为增量代价的速度起点。第一拍用当前舵向指令建扇区约束。静止起步时先对齐舵轮，`kinematics/mujoco_drive.py` 再将首步轮速映射到 MuJoCo 的舵向位置和驱动速度执行器。
- `config.py` 集中设置控制周期、预测步数、迭代数、权重和约束。平台默认使用 20 ms、6 步预测、最多 3 次凸化、3 m/s 的轮缘速度上限，以及约 10.21 rad/s 的舵角指令变化率上限，为位置伺服留出动态余量。论文轨迹在平台上默认用 4 s 生成参考，`P188_PAPER_DURATION` 可调整。
