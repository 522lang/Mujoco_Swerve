#include "config.h"

/* 路径点（与 config.py 中 BEZIER_WAYPOINTS 一致，绝对坐标） */
const double BEZIER_WAYPOINTS[MAX_WAYPOINTS][2] = {
    { 0.0,  0.0},
    { 2.0,  0.0},
    { 3.5,  0.2},
    { 4.5,  1.0},
    { 4.0,  2.8},
    { 2.0,  3.5},
    { 0.0,  2.0},
    {-1.0,  0.0},
};

/* LQR_Q = diag([8000.0, 10000.0, 8000.0, 200.0, 10.0, 0.0]) */
const double LQR_Q_DIAG[6] = {8000.0, 10000.0, 8000.0, 200.0, 10.0, 0.0};

/* LQR_R = diag([1.5, 1.5, 0.8]) */
const double LQR_R_DIAG[3] = {1.5, 1.5, 0.8};
