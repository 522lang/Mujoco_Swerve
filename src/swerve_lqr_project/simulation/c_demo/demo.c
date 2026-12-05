/*
 * demo.c —— 宿主机验证程序（不用于单片机）。
 *
 * 编译：
 *   gcc -O2 -Wall -Wextra -o demo demo.c bezier_path.c lqr_controller.c config.c -lm
 *
 * 用途：打印路径统计、LQR 增益矩阵与若干步跟踪结果，
 *       用于和原 Python 实现对照验证数值一致性。
 */
#include <stdio.h>
#include "bezier_path.h"
#include "lqr_controller.h"

int main(void)
{
    BezierPath path;
    LQRBezierTracker tracker;
    TrackerResult res;
    const double robot_xy[2] = {0.0, 0.0};
    int i, j;

    create_path(&path, robot_xy);
    printf("Bezier: %d waypoints, %d segments, %.6f m\n",
           path.n_waypoints, path.n_segments, path.total_length);
    printf("n_points = %d\n", path.n_points);
    printf("center = (%.6f, %.6f), extent = %.6f\n",
           path.center.x, path.center.y, path.extent);

    tracker_init(&tracker, &path);
    printf("LQR K =\n");
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 6; j++)
            printf("%16.10f ", tracker.K[i][j]);
        printf("\n");
    }

    /* 若干步合成状态更新，便于与 Python 对照 */
    {
        double x = 0.0, y = 0.0, yaw = 0.0;
        double vx = 0.0, vy = 0.0, omega = 0.0;
        double dt = CONTROL_DT;
        int step;

        for (step = 0; step < 5; step++) {
            tracker_update(&tracker, x, y, yaw, vx, vy, omega, dt, &res);
            printf("step %d: wvx=%.6f wvy=%.6f w=%.6f near=%d look=%d "
                   "end=%.6f rem=%.6f ex=%.6f ey=%.6f eyaw=%.6f done=%d\n",
                   step, res.world_vx, res.world_vy, res.omega,
                   res.nearest_index, res.lookahead_index,
                   res.distance_to_end, res.remaining_length,
                   res.error_x, res.error_y, res.error_yaw, res.done);

            /* 简单积分推进状态，仅用于演示 */
            x += res.world_vx * dt;
            y += res.world_vy * dt;
            vx = res.world_vx;
            vy = res.world_vy;
            omega = res.omega;
        }
    }

    return 0;
}
