"""Compatibility entry point for the original simulation command."""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "swerve_lqr_project"

from .simulation.cli import main
from .simulation.runner import TrackingSimulation, reset_sim, run_headless
from .simulation.viewer import run_viewer

__all__ = ["TrackingSimulation", "main", "reset_sim", "run_headless", "run_viewer"]


if __name__ == "__main__":
    main()
