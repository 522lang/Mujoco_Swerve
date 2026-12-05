#ifndef LQR_CONTROLLER_H
#define LQR_CONTROLLER_H

#include "bezier_path.h"

/* 对应 LQRBezierTracker.update() 返回的 dict */
typedef struct {
    double world_vx;
    double world_vy;
    double omega;
    int nearest_index;
    int lookahead_index;
    double distance_to_end;
    double remaining_length;
    double error_x;
    double error_y;
    double error_yaw;
    double final_yaw_error;
    int done;
} TrackerResult;

typedef struct {
    BezierPath *path;
    int progress;
    double K[3][6];   /* LQR 增益矩阵 */
} LQRBezierTracker;

/* 角度归一化到 [-pi, pi] */
double wrap_angle(double a);

/* 迭代求解离散时间 LQR 增益 K（3x6） */
void solve_lqr(const double A[6][6], const double B[6][3],
               const double Q[6][6], const double R[3][3],
               double K[3][6]);

/* 构造系统矩阵并计算 K */
void tracker_init(LQRBezierTracker *tracker, BezierPath *path);

/* 在局部窗口内寻找最近点，返回 progress（单调推进） */
int tracker_nearest(LQRBezierTracker *tracker, const double pos[2]);

/* 主控制更新 */
void tracker_update(LQRBezierTracker *tracker,
                    double x, double y, double yaw,
                    double vx, double vy, double omega, double dt,
                    TrackerResult *result);

#endif /* LQR_CONTROLLER_H */
