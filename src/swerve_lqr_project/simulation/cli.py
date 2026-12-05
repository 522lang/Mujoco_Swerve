"""MuJoCo 舵轮路径跟踪，支持 LQR 和论文 p188 的 MPC。"""
import argparse
import math

from ..config import DEFAULT_MAP, MAP_MODELS, SPIN_PATHS
from ..paths.presets import PATH_CHOICES
from .runner import TrackingSimulation, run_headless
from .viewer import run_viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("lqr", "p188"), default="lqr")
    parser.add_argument("--map", choices=MAP_MODELS, default=DEFAULT_MAP, help="场地地图")
    parser.add_argument("--path", choices=PATH_CHOICES, help="参考路线，省略时使用地图默认路线")
    parser.add_argument("--headless", type=float, metavar="SECONDS", help="无窗口运行的仿真秒数")
    args = parser.parse_args()
    if args.controller != "p188" and (args.path == "paper" or args.path in SPIN_PATHS):
        parser.error(f"--path {args.path} requires --controller p188")
    if args.headless is not None and (not math.isfinite(args.headless) or args.headless <= 0):
        parser.error("--headless requires a positive, finite duration")
    sim = TrackingSimulation(args.controller, args.path, map_name=args.map)
    if args.headless is None:
        run_viewer(sim)
    else:
        run_headless(sim, args.headless)
