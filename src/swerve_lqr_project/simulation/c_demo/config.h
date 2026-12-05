#ifndef CONFIG_H
#define CONFIG_H

/*
 * config.h —— 对应 Python 项目中的 config.py（仅包含 bezier_path 与
 * lqr_controller 两个模块用到的常量）。
 *
 * 面向单片机：所有尺寸在编译期确定，使用静态数组，不依赖动态内存分配。
 */

#define PI                      3.14159265358979323846

/* ---- 控制 ---- */
#define CONTROL_DT              (1.0 / 60.0)
#define LOOKAHEAD_DISTANCE      0.30

#define MAX_LINEAR_SPEED        50.0
#define MAX_ANGULAR_SPEED       50.0
#define MAX_LINEAR_ACCEL        100.0
#define MAX_ANGULAR_ACCEL       100.0
#define STOP_DISTANCE           0.01
#define STOP_YAW_ERROR          (3.0 * PI / 180.0)   /* math.radians(3.0) */
#define TARGET_SPEED            2.5

/* ---- 路径 ---- */
#define MAX_WAYPOINTS           8
#define MAX_SEGMENTS            (MAX_WAYPOINTS - 1)
#define BEZIER_SAMPLES_PER_SEGMENT 120
#define BEZIER_SMOOTHNESS       1.0

/* 1 = absolute（绝对坐标），0 = relative（相对机器人起点） */
#define PATH_COORDINATE_MODE_ABSOLUTE 1

#define MAX_POINTS              (MAX_SEGMENTS * BEZIER_SAMPLES_PER_SEGMENT)

/* ---- LQR ---- */
extern const double BEZIER_WAYPOINTS[MAX_WAYPOINTS][2];
extern const double LQR_Q_DIAG[6];   /* Q = diag([8000,10000,8000,200,10,0]) */
extern const double LQR_R_DIAG[3];   /* R = diag([1.5,1.5,0.8]) */

#endif /* CONFIG_H */
