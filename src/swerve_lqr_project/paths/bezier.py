"""Sample cubic paths and Bézier curves of arbitrary degree."""
from math import comb

import numpy as np


def bezier_point(t, p0, p1, p2, p3):
    s = 1.0 - t
    return s**3*p0 + 3*s*s*t*p1 + 3*s*t*t*p2 + t**3*p3

def bezier_derivative(t, p0, p1, p2, p3):
    s = 1.0 - t
    return 3*s*s*(p1-p0) + 6*s*t*(p2-p1) + 3*t*t*(p3-p2)

def build_segments(waypoints, smoothness, closed=False):
    w = np.asarray(waypoints, dtype=float)
    tangents = np.zeros_like(w)
    tangents[0] = w[1] - w[0]
    tangents[-1] = w[-1] - w[-2]
    if len(w) > 2:
        tangents[1:-1] = 0.5 * (w[2:] - w[:-2])
    if closed:
        tangents[0] = tangents[-1] = 0.5 * (w[1] - w[-2])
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
    def __init__(self, waypoints, samples=120, smoothness=1.0, closed=False, straight=False):
        self.waypoints = np.asarray(waypoints, dtype=float)
        if straight:
            self.segments = [
                np.linspace(a, b, 4) for a, b in zip(self.waypoints[:-1], self.waypoints[1:])
            ]
        else:
            self.segments = build_segments(self.waypoints, smoothness, closed)
        self.p0, self.p3 = self.waypoints[0], self.waypoints[-1]

        points, tangents = [], []
        for i, (p0, p1, p2, p3) in enumerate(self.segments):
            ts = np.linspace(0.0, 1.0, samples, endpoint=(i == len(self.segments)-1))
            for t in ts:
                points.append(bezier_point(t, p0, p1, p2, p3))
                d = bezier_derivative(t, p0, p1, p2, p3)
                n = np.linalg.norm(d)
                tangents.append(d / n if n > 1e-9 else (p3-p0)/np.linalg.norm(p3-p0))

        self._set_samples(points, tangents)

    @classmethod
    def from_control_points(cls, control_points, samples):
        """Sample one Bézier segment with the given control polygon."""
        path = cls.__new__(cls)
        path.waypoints = np.asarray(control_points, dtype=float)
        path.p0, path.p3 = path.waypoints[[0, -1]]
        path.segments = [path.waypoints]
        t = np.linspace(0.0, 1.0, samples)[:, None]

        def basis(degree):
            i = np.arange(degree + 1)
            return np.array([comb(degree, j) for j in i]) * t**i * (1 - t)**(degree - i)

        degree = len(path.waypoints) - 1
        points = basis(degree) @ path.waypoints
        derivatives = degree * (basis(degree - 1) @ np.diff(path.waypoints, axis=0))
        tangents = derivatives / np.maximum(
            np.linalg.norm(derivatives, axis=1, keepdims=True), 1e-12
        )
        path._set_samples(points, tangents)
        return path

    def _set_samples(self, points, tangents):
        self.points = np.asarray(points)
        self.tangents = np.asarray(tangents)
        ds = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.arc_length = np.r_[0.0, np.cumsum(ds)]
        self.total_length = float(self.arc_length[-1])

        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        self.center = 0.5 * (lo + hi)
        self.extent = float(max(hi - lo))
