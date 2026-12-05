#ifndef BEZIER_PATH_H
#define BEZIER_PATH_H

#include "config.h"

typedef struct {
    double x, y;
} Vec2;

typedef struct {
    Vec2 p0, p1, p2, p3;   /* 三次贝塞尔控制点 */
} BezierSegment;

typedef struct {
    int n_waypoints;
    int n_segments;
    int n_points;

    Vec2 waypoints[MAX_WAYPOINTS];
    BezierSegment segments[MAX_SEGMENTS];

    Vec2 p0, p3;           /* 首个 / 末个路径点 */

    Vec2 points[MAX_POINTS];      /* 采样点 */
    Vec2 tangents[MAX_POINTS];    /* 单位切向量 */
    double arc_length[MAX_POINTS];/* 累积弧长 */

    double total_length;
    Vec2 center;
    double extent;
} BezierPath;

/* 三次贝塞尔曲线点：t ∈ [0,1] */
void bezier_point(double t, const Vec2 *p0, const Vec2 *p1,
                  const Vec2 *p2, const Vec2 *p3, Vec2 *out);

/* 三次贝塞尔曲线一阶导 */
void bezier_derivative(double t, const Vec2 *p0, const Vec2 *p1,
                       const Vec2 *p2, const Vec2 *p3, Vec2 *out);

/* 由路径点构造各段控制点（Catmull-Rom 切线法） */
void build_segments(const Vec2 *waypoints, int n, double smoothness,
                    BezierSegment *segments);

/* 对应 BezierPath.__init__ */
void bezier_path_init(BezierPath *path, const Vec2 *waypoints, int n_waypoints,
                      int samples, double smoothness);

/* 对应 create_path(robot_xy)：使用 config 中的全局路点与坐标模式 */
void create_path(BezierPath *path, const double robot_xy[2]);

#endif /* BEZIER_PATH_H */
