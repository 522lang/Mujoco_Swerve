"""Rolling-horizon trajectory tracking using Algorithm 1 from p188.pdf."""

import math

import numpy as np
from scipy.optimize import minimize

from ..config import (
    P188_HORIZON, P188_MAX_ITERATIONS, P188_PAPER_DURATION, P188_PATH_SPEED,
    P188_PROXIMAL_WEIGHT, P188_Q, P188_R, P188_STEER_RATE, P188_STEER_RATE_MARGIN,
    P188_STOP_DISTANCE, P188_STOP_SPEED, P188_WHEEL_SPEED,
    SLOW_DOWN_DISTANCE, STOP_YAW_ERROR,
)
from ..kinematics.robot import wrap_angle
from ..kinematics.swerve import MODULE_POSITIONS, wheel_targets, wheel_velocity_matrices
from ..paths.reference import paper_profile, spin_profile


class P188Planner:
    def __init__(self, wheel_positions, dt):
        self.dt = dt
        self.steer_step = P188_STEER_RATE * P188_STEER_RATE_MARGIN * dt
        if not 0.0 < self.steer_step < np.pi / 2:
            raise ValueError("P188 requires 0 < steering rate × control period < π/2")
        wheel_count = len(wheel_positions)
        self.wheels = wheel_velocity_matrices(wheel_positions)
        horizon = P188_HORIZON
        self.wheel_map = np.kron(np.eye(horizon), self.wheels.reshape(-1, 3))
        self.wheel_map = self.wheel_map.reshape(horizon, wheel_count, 2, -1)
        self.previous = self.wheel_map[:-1]
        self.following = self.wheel_map[1:]
        # Eq. (16) uses p + R.T @ q. The pair includes both rotations.
        c, s = np.sin(self.steer_step), np.cos(self.steer_step)
        rotations = np.array([[[c, -s], [s, c]], [[c, s], [-s, c]]])
        self.b_map = self.previous + rotations[:, None, None] @ self.following
        difference = np.eye(horizon) - np.eye(horizon, k=-1)
        self.increments = np.kron(difference, np.eye(3))
        self.integrate = np.tri(horizon) * dt

    def tracking_problem(self, pose, reference, last_velocity):
        c, s = np.cos(pose[2]), np.sin(pose[2])
        body_to_world = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        # Freeze the frame at the measured pose as in (19). The newly applied
        # velocity v[k] is held over the interval ending at reference[k].
        pose_map = np.kron(self.integrate, body_to_world)
        cost_map = np.vstack((
            pose_map * np.tile(np.sqrt(P188_Q), P188_HORIZON)[:, None],
            self.increments * np.tile(np.sqrt(P188_R), P188_HORIZON)[:, None],
        ))
        offset = np.zeros((P188_HORIZON, 3))
        offset[0] = last_velocity
        target = np.concatenate((
            ((reference - pose) * np.sqrt(P188_Q)).ravel(),
            (offset * np.sqrt(P188_R)).ravel(),
        ))
        return cost_map, target

    def limit_speed(self, velocity):
        peak = np.linalg.norm(self.wheels @ velocity, axis=1).max()
        return velocity * (P188_WHEEL_SPEED / max(peak, P188_WHEEL_SPEED))

    def feasible(self, plan, rolling_angles):
        wheel_velocities = self.wheel_map @ plan
        if np.linalg.norm(wheel_velocities, axis=-1).max() > P188_WHEEL_SPEED + 1e-7:
            return False
        for wheels in wheel_velocities:
            targets, _ = wheel_targets(wheels, rolling_angles)
            if np.max(np.abs(targets - rolling_angles)) > self.steer_step + 1e-7:
                return False
            rolling_angles = targets
        previous, following = wheel_velocities[:-1], wheel_velocities[1:]
        dots = np.sum(previous * following, axis=-1)
        cross = previous[..., 0] * following[..., 1] - previous[..., 1] * following[..., 0]
        return np.all(dots * np.tan(self.steer_step) >= np.abs(cross) - 1e-9)

    def solve(self, cost_map, target, seed, rolling_angles):
        """Solve the convex QCQPs (15)–(17), retaining a feasible iterate."""
        first = self.wheel_map[0] @ seed
        axes = np.column_stack((np.cos(rolling_angles), np.sin(rolling_angles)))
        axes[np.sum(axes * first, axis=-1) < 0] *= -1
        normals = np.column_stack((-axes[:, 1], axes[:, 0]))
        along = axes * np.sin(self.steer_step)
        across = normals * np.cos(self.steer_step)
        first_cone = np.einsum(
            "sni,nij->snj", np.stack((along + across, along - across)), self.wheel_map[0]
        ).reshape(2 * len(axes), -1)
        cost_hessian = cost_map.T @ cost_map
        cost_linear = cost_map.T @ target
        wheel_maps = self.wheel_map.reshape(-1, 2, seed.size)
        wheel_cap_squared = P188_WHEEL_SPEED**2
        # (17) regularizes changes in u = v[k] - v[k-1].
        proximal = P188_PROXIMAL_WEIGHT * self.increments.T @ self.increments

        for _ in range(P188_MAX_ITERATIONS):
            anchor = self.b_map @ seed
            b_gradient = np.einsum("...i,...ij->...j", anchor, self.b_map)
            b_offset = 0.5 * np.sum(anchor**2, axis=-1)

            def constraints(v):
                wheels = self.wheel_map @ v
                squared = np.sum(wheels**2, axis=-1)
                a = 0.5 * (squared[:-1] + squared[1:])
                cone = b_gradient @ v - b_offset - a
                return np.concatenate((
                    first_cone @ v, (wheel_cap_squared - squared).ravel(), cone.ravel()
                ))

            def jacobian(v):
                wheels = wheel_maps @ v
                gradients = np.einsum("ni,nij->nj", wheels, wheel_maps)
                gradients = gradients.reshape(P188_HORIZON, len(axes), -1)
                cone = b_gradient - gradients[:-1] - gradients[1:]
                return np.vstack((
                    first_cone, -2.0 * gradients.reshape(-1, v.size),
                    cone.reshape(-1, v.size),
                ))

            def objective(v):
                delta = v - seed
                error = cost_map @ v - target
                return error @ error + delta @ proximal @ delta

            result = minimize(
                objective, seed,
                jac=lambda v: 2.0 * (cost_hessian @ v - cost_linear + proximal @ (v - seed)),
                constraints={"type": "ineq", "fun": constraints, "jac": jacobian},
                method="SLSQP", options={"maxiter": 30, "ftol": 1e-9},
            )
            candidate = result.x
            if (
                not np.all(np.isfinite(candidate))
                or constraints(candidate).min() < -1e-7
                or not self.feasible(candidate, rolling_angles)
                or objective(candidate) > objective(seed) + 1e-9
            ):
                break
            change = np.linalg.norm(self.increments @ (candidate - seed))
            seed = candidate
            if change < 1e-4:
                break
        return seed


class P188BezierTracker:
    def __init__(self, path, initial_yaw, dt, paper=False, *, spin=None):
        self.path = path
        self.paper = paper
        self.duration = P188_PAPER_DURATION if paper else None
        self.spin_turns = None
        final_turns = float(paper)
        if spin is not None:
            _, self.duration, turns = spin
            self.spin_turns = np.asarray(turns, dtype=float)
            final_turns = self.spin_turns[-1]
        self.planner = P188Planner(list(MODULE_POSITIONS.values()), dt)
        self.initial_yaw = self.yaw = initial_yaw
        self.final_yaw = initial_yaw + 2 * np.pi * final_turns
        self.progress = 0
        self.elapsed = 0.0
        self.started = False
        self.plan = None
        self.last_velocity = np.zeros(3)
        self.times = dt * np.arange(1, P188_HORIZON + 1)
        self.parameters = np.linspace(0.0, 1.0, len(path.points))

    def reference(self, position):
        path = self.path
        local = path.points[self.progress:self.progress + 120]
        self.progress += int(np.argmin(np.sum((local - position)**2, axis=1)))
        arc = path.arc_length
        remaining = path.total_length - arc[self.progress]
        if self.paper:
            distances, yaw = paper_profile(
                path, self.parameters, self.elapsed + self.times, self.duration, self.initial_yaw
            )
        elif self.spin_turns is not None:
            distances, yaw = spin_profile(
                path, self.spin_turns, self.elapsed + self.times, self.duration, self.initial_yaw
            )
        else:
            # Advance in arc length and taper the reference speed near the goal.
            speed = P188_PATH_SPEED * min(1.0, remaining / SLOW_DOWN_DISTANCE)
            distances = np.minimum(arc[self.progress] + speed * self.times, path.total_length)
            yaw = np.full(P188_HORIZON, self.initial_yaw)
        xy = [np.interp(distances, arc, component) for component in path.points.T]
        index = min(np.searchsorted(arc, distances[0]), len(arc) - 1)
        return np.column_stack((*xy, yaw)), index, remaining

    def update(self, pose, measured_velocity, angles, measured_angles):
        self.yaw += wrap_angle(pose[2] - self.yaw)
        pose = np.array([pose[0], pose[1], self.yaw])
        reference, index, remaining = self.reference(pose[:2])
        end_distance = np.linalg.norm(pose[:2] - self.path.p3)
        yaw_error = self.yaw - self.final_yaw
        at_goal = (
            end_distance < P188_STOP_DISTANCE and remaining < 0.10
            and abs(yaw_error) < STOP_YAW_ERROR
            and np.linalg.norm(measured_velocity) < P188_STOP_SPEED
            and np.linalg.norm(self.last_velocity) < P188_STOP_SPEED
            and (self.duration is None or self.elapsed >= self.duration)
        )
        cost_map, target = self.planner.tracking_problem(pose, reference, self.last_velocity)
        next_angles, speeds = angles, np.zeros_like(angles)
        command = np.zeros(3)
        if not at_goal:
            command, next_angles, speeds = self._plan_step(
                cost_map, target, angles, measured_angles
            )
        if self.started:
            self.elapsed += self.planner.dt
        self.last_velocity = command
        return {
            "body_velocity": command,
            "wheel_angles": next_angles,
            "wheel_speeds": speeds,
            "nearest_index": self.progress,
            "lookahead_index": index,
            "distance_to_end": end_distance,
            "error_x": pose[0] - reference[0, 0],
            "error_y": pose[1] - reference[0, 1],
            "final_yaw_error": yaw_error,
            "done": at_goal,
        }

    def _plan_step(self, cost_map, target, angles, measured_angles):
        planner = self.planner
        if self.plan is None or np.linalg.norm(self.plan) < 1e-4:
            # At rest, zero wheel vectors have no direction. Select a rolling
            # direction with the unconstrained cost, then align before moving.
            desired = np.linalg.lstsq(cost_map, target, rcond=None)[0][:3]
            desired = planner.limit_speed(desired)
            proposed, _ = wheel_targets(planner.wheels @ desired, angles)
            delta = proposed - angles
            if (
                np.max(np.abs(delta)) > planner.steer_step
                or np.max(np.abs(proposed - measured_angles)) > planner.steer_step
            ):
                self.plan = None
                limited = angles + np.clip(delta, -planner.steer_step, planner.steer_step)
                return np.zeros(3), limited, np.zeros_like(angles)
            seed = np.tile(desired, P188_HORIZON)
        else:
            seed = np.concatenate((self.plan[3:], self.plan[-3:]))
            if not planner.feasible(seed, angles):
                seed = np.tile(self.last_velocity, P188_HORIZON)

        self.plan = planner.solve(cost_map, target, seed, angles)
        velocity = self.plan[:3]
        next_angles, speeds = wheel_targets(planner.wheels @ velocity, angles)
        next_angles = angles + np.clip(
            next_angles - angles, -planner.steer_step, planner.steer_step
        )
        self.started = True
        return velocity, next_angles, speeds
