# Repository Guidelines

## Project Structure & Module Organization

The main MuJoCo simulation lives in `src/swerve_lqr_project/`. `main.py` runs the loop; `config.py` holds waypoints, control gains, and the model path; `bezier_path.py`, `lqr_controller.py`, `robot.py`, `swerve.py`, and `view.py` separate path planning, control, robot state, wheel commands, and rendering. The scene is `src/envir.xml`, which includes `src/robot_test.xml` and uses textures and STL files under `src/meshes/`. `assets/` contains earlier single-file experiments and manual checks. `src/meshes/swerve_lqr_project/` is a second project copy; check which version you are editing before changing shared logic. `bezier/` contains a separate Bezier experiment.

## Build, Test, and Development Commands

From the repository root:

```bash
python -m pip install -r src/meshes/swerve_lqr_project/requirements.txt
python src/swerve_lqr_project/main.py
cd src/swerve_lqr_project && gcc -O2 -Wall -Wextra -o demo demo.c bezier_path.c lqr_controller.c config.c -lm && ./demo
```

The requirements file lists NumPy, MuJoCo, and GLFW. The Python command opens the interactive simulation; use `R` to reset, `T` to toggle the top view, and `Esc` to exit. The C command builds and runs a numerical comparison demo. A graphical desktop is needed for the Python viewer.

## Coding Style & Naming Conventions

Use four spaces in Python, `snake_case` for functions and modules, `PascalCase` for classes, and uppercase names for configuration constants. Keep tunable path and controller values in `config.py`. Follow the surrounding C style and compile with `-Wall -Wextra`. No formatter or linter configuration is present; keep changes focused and avoid unrelated reformatting. Preserve XML asset paths when moving models or meshes.

## Testing Guidelines

There is no automated test suite or coverage target. For simulation changes, run `main.py` and check startup, path tracking, reset, and camera controls. Run the C demo when changing Bezier or LQR math and compare its printed values with the Python behavior. `assets/test.py` and `assets/test_wheel_speed.py` are manual scripts, not a test framework; run them from `assets/` because they use relative XML paths. Name any new automated Python tests `test_*.py`.

## Commit & Pull Request Guidelines

This checkout has no readable Git history, so no established commit convention can be verified. Use short imperative subjects such as `Fix wheel steering offset`. In pull requests, describe the changed behavior, affected model or controller files, and commands used to verify it. Link an issue when relevant and include screenshots or a short recording for visible simulation changes.
