import math
import numpy as np
from config import (
    CONTROL_DT, LOOKAHEAD_DISTANCE,
    LQR_Q, LQR_R,
    MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED,
    MAX_LINEAR_ACCEL, MAX_ANGULAR_ACCEL,
    STOP_DISTANCE, STOP_YAW_ERROR,
)

def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))

def solve_lqr(A, B, Q, R, max_iter=1000, tol=1e-10):
    P = Q.copy()
    for _ in range(max_iter):
        K = np.linalg.solve(R + B.T@P@B, B.T@P@A)
        Pn = Q + A.T@P@A - A.T@P@B@K
        if np.max(np.abs(Pn - P)) < tol:
            P = Pn
            break
        P = Pn
    return np.linalg.solve(R + B.T@P@B, B.T@P@A)

class LQRBezierTracker:
    def __init__(self, path):
        self.path = path
        self.progress = 0

        dt = CONTROL_DT
        A = np.eye(6)
        A[0,3] = A[1,4] = A[2,5] = dt

        B = np.zeros((6,3))
        B[0,0] = B[1,1] = B[2,2] = 0.5 * dt * dt
        B[3,0] = B[4,1] = B[5,2] = dt

        self.K = solve_lqr(A, B, LQR_Q, LQR_R)
        print("LQR K =\n", self.K)

    def _nearest(self, pos):
        start = max(0, self.progress - 5)
        end = min(len(self.path.points), self.progress + 220)
        local = self.path.points[start:end]
        idx = start + int(np.argmin(np.sum((local - pos)**2, axis=1)))
        self.progress = max(self.progress, idx)
        return self.progress

    def update(self, x, y, yaw, vx, vy, omega, dt):
        dt = max(float(dt), 1e-4)
        pos = np.array([x, y])
        nearest = self._nearest(pos)

        target_s = self.path.arc_length[nearest] + LOOKAHEAD_DISTANCE
        lookahead = min(
            int(np.searchsorted(self.path.arc_length, target_s)),
            len(self.path.points) - 1
        )

        ref_pos = self.path.points[lookahead]
        tangent = self.path.tangents[lookahead]
        target_yaw = math.atan2(tangent[1], tangent[0])

        # 纯 LQR：参考速度为 0，不叠加贝塞尔速度前馈
        state = np.array([x, y, yaw, vx, vy, omega])
        ref = np.array([ref_pos[0], ref_pos[1], target_yaw, 0.0, 0.0, 0.0])
        error = state - ref
        error[2] = wrap_angle(yaw - target_yaw)

        ax, ay, alpha = -self.K @ error

        a = np.array([ax, ay])
        an = np.linalg.norm(a)
        if an > MAX_LINEAR_ACCEL:
            a *= MAX_LINEAR_ACCEL / an
        ax, ay = a
        alpha = float(np.clip(alpha, -MAX_ANGULAR_ACCEL, MAX_ANGULAR_ACCEL))

        world_v = np.array([vx + ax*dt, vy + ay*dt])
        vn = np.linalg.norm(world_v)
        if vn > MAX_LINEAR_SPEED:
            world_v *= MAX_LINEAR_SPEED / vn
        omega_cmd = float(np.clip(
            omega + alpha*dt,
            -MAX_ANGULAR_SPEED,
            MAX_ANGULAR_SPEED
        ))

        remaining = self.path.total_length - self.path.arc_length[nearest]
        end_dist = float(np.linalg.norm(self.path.p3 - pos))
        yaw_error = wrap_angle(yaw - target_yaw)
        done = (
            end_dist < STOP_DISTANCE
            and remaining < 0.10
            and abs(yaw_error) < STOP_YAW_ERROR
        )

        if done:
            world_v[:] = 0.0
            omega_cmd = 0.0

        return {
            "world_vx": float(world_v[0]),
            "world_vy": float(world_v[1]),
            "omega": omega_cmd,
            "nearest_index": nearest,
            "lookahead_index": lookahead,
            "distance_to_end": end_dist,
            "remaining_length": remaining,
            "error_x": float(error[0]),
            "error_y": float(error[1]),
            "error_yaw": float(error[2]),
            "final_yaw_error": float(yaw_error),
            "done": done,
        }
