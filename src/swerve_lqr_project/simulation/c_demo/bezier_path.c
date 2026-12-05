#include <math.h>
#include "bezier_path.h"

void bezier_point(double t, const Vec2 *p0, const Vec2 *p1,
                  const Vec2 *p2, const Vec2 *p3, Vec2 *out)
{
    double s = 1.0 - t;
    double b0 = s * s * s;
    double b1 = 3.0 * s * s * t;
    double b2 = 3.0 * s * t * t;
    double b3 = t * t * t;
    out->x = b0 * p0->x + b1 * p1->x + b2 * p2->x + b3 * p3->x;
    out->y = b0 * p0->y + b1 * p1->y + b2 * p2->y + b3 * p3->y;
}

void bezier_derivative(double t, const Vec2 *p0, const Vec2 *p1,
                       const Vec2 *p2, const Vec2 *p3, Vec2 *out)
{
    double s = 1.0 - t;
    double c0 = 3.0 * s * s;
    double c1 = 6.0 * s * t;
    double c2 = 3.0 * t * t;
    out->x = c0 * (p1->x - p0->x) + c1 * (p2->x - p1->x) + c2 * (p3->x - p2->x);
    out->y = c0 * (p1->y - p0->y) + c1 * (p2->y - p1->y) + c2 * (p3->y - p2->y);
}

void build_segments(const Vec2 *waypoints, int n, double smoothness,
                    BezierSegment *segments)
{
    Vec2 w[MAX_WAYPOINTS];
    Vec2 tangents[MAX_WAYPOINTS];
    int i;

    for (i = 0; i < n; i++)
        w[i] = waypoints[i];

    /* tangents[0] = w[1] - w[0] */
    tangents[0].x = w[1].x - w[0].x;
    tangents[0].y = w[1].y - w[0].y;

    /* tangents[-1] = w[-1] - w[-2] */
    tangents[n - 1].x = w[n - 1].x - w[n - 2].x;
    tangents[n - 1].y = w[n - 1].y - w[n - 2].y;

    if (n > 2) {
        /* tangents[1:-1] = 0.5 * (w[2:] - w[:-2]) */
        for (i = 1; i < n - 1; i++) {
            tangents[i].x = 0.5 * (w[i + 1].x - w[i - 1].x);
            tangents[i].y = 0.5 * (w[i + 1].y - w[i - 1].y);
        }
    }

    /* tangents *= smoothness */
    for (i = 0; i < n; i++) {
        tangents[i].x *= smoothness;
        tangents[i].y *= smoothness;
    }

    /* 每段：(w[i], w[i]+t[i]/3, w[i+1]-t[i+1]/3, w[i+1]) */
    for (i = 0; i < n - 1; i++) {
        segments[i].p0 = w[i];
        segments[i].p1.x = w[i].x + tangents[i].x / 3.0;
        segments[i].p1.y = w[i].y + tangents[i].y / 3.0;
        segments[i].p2.x = w[i + 1].x - tangents[i + 1].x / 3.0;
        segments[i].p2.y = w[i + 1].y - tangents[i + 1].y / 3.0;
        segments[i].p3 = w[i + 1];
    }
}

void bezier_path_init(BezierPath *path, const Vec2 *waypoints, int n_waypoints,
                      int samples, double smoothness)
{
    int i, seg, k;
    int n_points = 0;

    path->n_waypoints = n_waypoints;
    path->n_segments = n_waypoints - 1;

    for (i = 0; i < n_waypoints; i++)
        path->waypoints[i] = waypoints[i];

    build_segments(waypoints, n_waypoints, smoothness, path->segments);

    path->p0 = waypoints[0];
    path->p3 = waypoints[n_waypoints - 1];

    /*
     * 采样：与 np.linspace(0,1,samples,endpoint=...) 一致。
     *   非末段 endpoint=False -> t = k / samples
     *   末段   endpoint=True  -> t = k / (samples - 1)
     * 总点数 = n_segments * samples
     */
    for (seg = 0; seg < path->n_segments; seg++) {
        const BezierSegment *s = &path->segments[seg];
        int is_last = (seg == path->n_segments - 1);

        for (k = 0; k < samples; k++) {
            double t;
            Vec2 p, d;
            double n;

            if (is_last)
                t = (double)k / (double)(samples - 1);
            else
                t = (double)k / (double)samples;

            bezier_point(t, &s->p0, &s->p1, &s->p2, &s->p3, &p);
            bezier_derivative(t, &s->p0, &s->p1, &s->p2, &s->p3, &d);

            n = sqrt(d.x * d.x + d.y * d.y);
            if (n > 1e-9) {
                d.x /= n;
                d.y /= n;
            } else {
                /* 兜底：退化时用段首尾方向 */
                double e = sqrt((s->p3.x - s->p0.x) * (s->p3.x - s->p0.x) +
                                (s->p3.y - s->p0.y) * (s->p3.y - s->p0.y));
                d.x = (s->p3.x - s->p0.x) / e;
                d.y = (s->p3.y - s->p0.y) / e;
            }

            path->points[n_points] = p;
            path->tangents[n_points] = d;
            n_points++;
        }
    }
    path->n_points = n_points;

    /* 累积弧长：arc_length[0] = 0, 后续累加相邻点距离 */
    path->arc_length[0] = 0.0;
    for (i = 1; i < n_points; i++) {
        double dx = path->points[i].x - path->points[i - 1].x;
        double dy = path->points[i].y - path->points[i - 1].y;
        path->arc_length[i] = path->arc_length[i - 1] + sqrt(dx * dx + dy * dy);
    }
    path->total_length = path->arc_length[n_points - 1];

    /* center / extent */
    {
        double minx = path->points[0].x, maxx = path->points[0].x;
        double miny = path->points[0].y, maxy = path->points[0].y;
        double ex, ey;

        for (i = 1; i < n_points; i++) {
            if (path->points[i].x < minx) minx = path->points[i].x;
            if (path->points[i].x > maxx) maxx = path->points[i].x;
            if (path->points[i].y < miny) miny = path->points[i].y;
            if (path->points[i].y > maxy) maxy = path->points[i].y;
        }

        path->center.x = 0.5 * (minx + maxx);
        path->center.y = 0.5 * (miny + maxy);
        ex = maxx - minx;
        ey = maxy - miny;
        path->extent = (ex > ey) ? ex : ey;
    }
}

void create_path(BezierPath *path, const double robot_xy[2])
{
    Vec2 w[MAX_WAYPOINTS];
    int i;

    for (i = 0; i < MAX_WAYPOINTS; i++) {
        w[i].x = BEZIER_WAYPOINTS[i][0];
        w[i].y = BEZIER_WAYPOINTS[i][1];
    }

    if (!PATH_COORDINATE_MODE_ABSOLUTE) {
        for (i = 0; i < MAX_WAYPOINTS; i++) {
            w[i].x += robot_xy[0];
            w[i].y += robot_xy[1];
        }
    }

    bezier_path_init(path, w, MAX_WAYPOINTS,
                     BEZIER_SAMPLES_PER_SEGMENT, BEZIER_SMOOTHNESS);
}
