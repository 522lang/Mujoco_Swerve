import math
from ..config import VELOCITY_FILTER_ALPHA, CONTROL_DT

def wrap_angle(a):
    return math.atan2(math.sin(a), math.cos(a))

def get_pose(data):
    x, y = float(data.qpos[0]), float(data.qpos[1])
    qw, qx, qy, qz = map(float, data.qpos[3:7])
    yaw = math.atan2(
        2.0*(qw*qz + qx*qy),
        1.0 - 2.0*(qy*qy + qz*qz)
    )
    return x, y, yaw

def world_to_body(vx, vy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return vx*c + vy*s, -vx*s + vy*c

class VelocityEstimator:
    def __init__(self, data):
        x, y, yaw = get_pose(data)
        self.prev = (x, y, yaw, float(data.time))
        self.vx = self.vy = self.omega = 0.0

    def reset(self, data):
        self.__init__(data)

    def update(self, data):
        x, y, yaw = get_pose(data)
        px, py, pyaw, pt = self.prev
        dt = float(data.time) - pt
        if dt <= 1e-6:
            return self.vx, self.vy, self.omega, CONTROL_DT

        a = VELOCITY_FILTER_ALPHA
        self.vx = a*((x-px)/dt) + (1-a)*self.vx
        self.vy = a*((y-py)/dt) + (1-a)*self.vy
        self.omega = a*(wrap_angle(yaw-pyaw)/dt) + (1-a)*self.omega
        self.prev = (x, y, yaw, float(data.time))
        return self.vx, self.vy, self.omega, dt
