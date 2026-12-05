import numpy as np
from config import (
    BEZIER_WAYPOINTS, PATH_COORDINATE_MODE,
    BEZIER_SAMPLES_PER_SEGMENT, BEZIER_SMOOTHNESS
)

def bezier_point(t, p0, p1, p2, p3):
    s = 1.0 - t
    return s**3*p0 + 3*s*s*t*p1 + 3*s*t*t*p2 + t**3*p3

def bezier_derivative(t, p0, p1, p2, p3):
    s = 1.0 - t
    return 3*s*s*(p1-p0) + 6*s*t*(p2-p1) + 3*t*t*(p3-p2)

def build_segments(waypoints, smoothness):
    w = np.asarray(waypoints, dtype=float)
    tangents = np.zeros_like(w)
    tangents[0] = w[1] - w[0]
    tangents[-1] = w[-1] - w[-2]
    if len(w) > 2:
        tangents[1:-1] = 0.5 * (w[2:] - w[:-2])
    tangents *= smoothness

    return [
        (
            w[i],
            w[i] + tangents[i] / 3.0,
            w[i+1] - tangents[i+1] / 3.0,
            w[i+1],
        )
        for i in range(len(w) - 1)
    ]

class BezierPath:
    def __init__(self, waypoints, samples=120, smoothness=1.0):
        self.waypoints = np.asarray(waypoints, dtype=float)
        self.segments = build_segments(self.waypoints, smoothness)
        self.p0, self.p3 = self.waypoints[0], self.waypoints[-1]

        points, tangents = [], []
        for i, (p0, p1, p2, p3) in enumerate(self.segments):
            ts = np.linspace(0.0, 1.0, samples, endpoint=(i == len(self.segments)-1))
            for t in ts:
                points.append(bezier_point(t, p0, p1, p2, p3))
                d = bezier_derivative(t, p0, p1, p2, p3)
                n = np.linalg.norm(d)
                tangents.append(d / n if n > 1e-9 else (p3-p0)/np.linalg.norm(p3-p0))

        self.points = np.asarray(points)
        self.tangents = np.asarray(tangents)
        ds = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.arc_length = np.r_[0.0, np.cumsum(ds)]
        self.total_length = float(self.arc_length[-1])

        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        self.center = 0.5 * (lo + hi)
        self.extent = float(max(hi - lo))

def create_path(robot_xy):
    waypoints = BEZIER_WAYPOINTS.copy()
    if PATH_COORDINATE_MODE.lower() == "relative":
        waypoints += np.asarray(robot_xy)

    path = BezierPath(
        waypoints,
        BEZIER_SAMPLES_PER_SEGMENT,
        BEZIER_SMOOTHNESS
    )
    print(f"Bezier: {len(path.waypoints)} waypoints, "
          f"{len(path.segments)} segments, {path.total_length:.3f} m")
    return path
