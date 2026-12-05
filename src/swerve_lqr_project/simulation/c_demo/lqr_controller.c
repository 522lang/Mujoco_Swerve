#include <math.h>
#include "lqr_controller.h"

double wrap_angle(double a)
{
    return atan2(sin(a), cos(a));
}

/* C[m x n] = A[m x k] * B[k x n]，全部按行主序的扁平指针传入 */
static void matmul(int m, int n, int k,
                   const double *A, const double *B, double *C)
{
    int i, j, l;
    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            double s = 0.0;
            for (l = 0; l < k; l++)
                s += A[i * k + l] * B[l * n + j];
            C[i * n + j] = s;
        }
    }
}

/* 求解 M[3x3] * X[3x6] = N[3x6]，高斯消元（列主元），结果写入 X */
static void solve_3x3_rhs6(const double M[3][3], const double N[3][6],
                           double X[3][6])
{
    double a[3][3];
    double b[3][6];
    int i, j, k, piv;
    const int n = 3;

    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++)
            a[i][j] = M[i][j];
    for (i = 0; i < n; i++)
        for (j = 0; j < 6; j++)
            b[i][j] = N[i][j];

    /* 前向消元 */
    for (i = 0; i < n; i++) {
        piv = i;
        for (k = i + 1; k < n; k++)
            if (fabs(a[k][i]) > fabs(a[piv][i]))
                piv = k;

        if (fabs(a[piv][i]) < 1e-15)
            continue; /* 奇异，跳过（实际 LQR 中不会发生） */

        if (piv != i) {
            for (k = i; k < n; k++) {
                double t = a[i][k]; a[i][k] = a[piv][k]; a[piv][k] = t;
            }
            for (k = 0; k < 6; k++) {
                double t = b[i][k]; b[i][k] = b[piv][k]; b[piv][k] = t;
            }
        }

        for (k = i + 1; k < n; k++) {
            double f = a[k][i] / a[i][i];
            for (j = i; j < n; j++)
                a[k][j] -= f * a[i][j];
            for (j = 0; j < 6; j++)
                b[k][j] -= f * b[i][j];
        }
    }

    /* 回代 */
    for (i = n - 1; i >= 0; i--) {
        if (fabs(a[i][i]) < 1e-15) {
            for (j = 0; j < 6; j++)
                X[i][j] = 0.0;
            continue;
        }
        for (j = 0; j < 6; j++) {
            double s = b[i][j];
            for (k = i + 1; k < n; k++)
                s -= a[i][k] * X[k][j];
            X[i][j] = s / a[i][i];
        }
    }
}

void solve_lqr(const double A[6][6], const double B[6][3],
               const double Q[6][6], const double R[3][3],
               double K[3][6])
{
    double P[6][6], Pn[6][6];
    double Bt[3][6];      /* B^T */
    double At[6][6];      /* A^T */
    double tmp36[3][6];   /* B^T @ P */
    double M[3][3];       /* R + B^T @ P @ B */
    double N[3][6];       /* B^T @ P @ A */
    double AtP[6][6];     /* A^T @ P */
    double AtPA[6][6];    /* A^T @ P @ A */
    double AtPB[6][3];    /* A^T @ P @ B */
    double AtPBK[6][6];   /* A^T @ P @ B @ K */
    double Knew[3][6];
    int iter, i, j;

    /* P = Q */
    for (i = 0; i < 6; i++)
        for (j = 0; j < 6; j++)
            P[i][j] = Q[i][j];

    /* 预计算转置 */
    for (i = 0; i < 3; i++)
        for (j = 0; j < 6; j++)
            Bt[i][j] = B[j][i];
    for (i = 0; i < 6; i++)
        for (j = 0; j < 6; j++)
            At[i][j] = A[j][i];

    for (iter = 0; iter < 1000; iter++) {
        /* K = solve(R + B^T P B, B^T P A) */
        matmul(3, 6, 6, (const double *)Bt, (const double *)P, (double *)tmp36);
        matmul(3, 3, 6, (const double *)tmp36, (const double *)B, (double *)M);
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++)
                M[i][j] += R[i][j];
        matmul(3, 6, 6, (const double *)tmp36, (const double *)A, (double *)N);
        solve_3x3_rhs6(M, N, Knew);

        /* Pn = Q + A^T P A - A^T P B K */
        matmul(6, 6, 6, (const double *)At, (const double *)P, (double *)AtP);
        matmul(6, 6, 6, (const double *)AtP, (const double *)A, (double *)AtPA);
        matmul(6, 3, 6, (const double *)AtP, (const double *)B, (double *)AtPB);
        matmul(6, 6, 3, (const double *)AtPB, (const double *)Knew, (double *)AtPBK);

        {
            double maxdiff = 0.0;
            for (i = 0; i < 6; i++) {
                for (j = 0; j < 6; j++) {
                    double d;
                    Pn[i][j] = Q[i][j] + AtPA[i][j] - AtPBK[i][j];
                    d = fabs(Pn[i][j] - P[i][j]);
                    if (d > maxdiff) maxdiff = d;
                }
            }
            if (maxdiff < 1e-10) {
                for (i = 0; i < 6; i++)
                    for (j = 0; j < 6; j++)
                        P[i][j] = Pn[i][j];
                break;
            }
            for (i = 0; i < 6; i++)
                for (j = 0; j < 6; j++)
                    P[i][j] = Pn[i][j];
        }
    }

    /* 用最终 P 再解一次 K */
    matmul(3, 6, 6, (const double *)Bt, (const double *)P, (double *)tmp36);
    matmul(3, 3, 6, (const double *)tmp36, (const double *)B, (double *)M);
    for (i = 0; i < 3; i++)
        for (j = 0; j < 3; j++)
            M[i][j] += R[i][j];
    matmul(3, 6, 6, (const double *)tmp36, (const double *)A, (double *)N);
    solve_3x3_rhs6(M, N, K);
}

void tracker_init(LQRBezierTracker *tracker, BezierPath *path)
{
    double A[6][6];
    double B[6][3];
    double Q[6][6];
    double R[3][3];
    int i, j;
    double dt = CONTROL_DT;

    tracker->path = path;
    tracker->progress = 0;

    /* A = eye(6), A[0,3]=A[1,4]=A[2,5]=dt */
    for (i = 0; i < 6; i++)
        for (j = 0; j < 6; j++)
            A[i][j] = (i == j) ? 1.0 : 0.0;
    A[0][3] = A[1][4] = A[2][5] = dt;

    /* B = zeros(6,3) */
    for (i = 0; i < 6; i++)
        for (j = 0; j < 3; j++)
            B[i][j] = 0.0;
    B[0][0] = B[1][1] = B[2][2] = 0.5 * dt * dt;
    B[3][0] = B[4][1] = B[5][2] = dt;

    /* Q = diag(LQR_Q_DIAG), R = diag(LQR_R_DIAG) */
    for (i = 0; i < 6; i++)
        for (j = 0; j < 6; j++)
            Q[i][j] = (i == j) ? LQR_Q_DIAG[i] : 0.0;
    for (i = 0; i < 3; i++)
        for (j = 0; j < 3; j++)
            R[i][j] = (i == j) ? LQR_R_DIAG[i] : 0.0;

    solve_lqr(A, B, Q, R, tracker->K);
}

int tracker_nearest(LQRBezierTracker *tracker, const double pos[2])
{
    BezierPath *path = tracker->path;
    int start, end, i;
    int best_i = 0;
    double best = 1e300;

    start = tracker->progress - 5;
    if (start < 0) start = 0;

    end = tracker->progress + 220;
    if (end > path->n_points) end = path->n_points;

    for (i = start; i < end; i++) {
        double dx = path->points[i].x - pos[0];
        double dy = path->points[i].y - pos[1];
        double d = dx * dx + dy * dy;
        if (d < best) {
            best = d;
            best_i = i;
        }
    }

    /* progress 单调推进 */
    if (best_i > tracker->progress)
        tracker->progress = best_i;

    return tracker->progress;
}

void tracker_update(LQRBezierTracker *tracker,
                    double x, double y, double yaw,
                    double vx, double vy, double omega, double dt,
                    TrackerResult *result)
{
    BezierPath *path = tracker->path;
    double pos[2];
    int nearest, lookahead;
    double target_s;
    double ref_pos_x, ref_pos_y, tangent_x, tangent_y;
    double target_yaw, reference_vx, reference_vy;
    double state[6], ref[6], error[6];
    double yaw_err;
    double ax, ay, alpha;
    double an, vn;
    double world_vx, world_vy, omega_cmd;
    double remaining, end_dist;
    int done;
    int i, j;

    if (dt < 1e-4) dt = 1e-4;

    pos[0] = x;
    pos[1] = y;

    nearest = tracker_nearest(tracker, pos);

    target_s = path->arc_length[nearest] + LOOKAHEAD_DISTANCE;

    /* 对应 np.searchsorted(arc_length, target_s)：首个 >= target_s 的下标 */
    {
        int lo = 0, hi = path->n_points;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (path->arc_length[mid] >= target_s)
                hi = mid;
            else
                lo = mid + 1;
        }
        lookahead = lo;
        if (lookahead > path->n_points - 1)
            lookahead = path->n_points - 1;
    }

    ref_pos_x = path->points[lookahead].x;
    ref_pos_y = path->points[lookahead].y;
    tangent_x = path->tangents[lookahead].x;
    tangent_y = path->tangents[lookahead].y;
    target_yaw = atan2(tangent_y, tangent_x);

    reference_vx = TARGET_SPEED * tangent_x;
    reference_vy = TARGET_SPEED * tangent_y;

    state[0] = x;   state[1] = y;   state[2] = yaw;
    state[3] = vx;  state[4] = vy;  state[5] = omega;

    ref[0] = ref_pos_x;    ref[1] = ref_pos_y;    ref[2] = target_yaw;
    ref[3] = reference_vx; ref[4] = reference_vy; ref[5] = 0.0;

    for (i = 0; i < 6; i++)
        error[i] = state[i] - ref[i];
    yaw_err = wrap_angle(yaw - target_yaw);
    error[2] = yaw_err;

    /* [ax, ay, alpha] = -K @ error */
    {
        double acc[3];
        for (i = 0; i < 3; i++) {
            double s = 0.0;
            for (j = 0; j < 6; j++)
                s += tracker->K[i][j] * error[j];
            acc[i] = -s;
        }
        ax = acc[0];
        ay = acc[1];
        alpha = acc[2];
    }

    /* 线加速度限幅 */
    an = sqrt(ax * ax + ay * ay);
    if (an > MAX_LINEAR_ACCEL) {
        ax *= MAX_LINEAR_ACCEL / an;
        ay *= MAX_LINEAR_ACCEL / an;
    }
    if (alpha > MAX_ANGULAR_ACCEL) alpha = MAX_ANGULAR_ACCEL;
    if (alpha < -MAX_ANGULAR_ACCEL) alpha = -MAX_ANGULAR_ACCEL;

    /* 世界速度 */
    world_vx = vx + ax * dt;
    world_vy = vy + ay * dt;
    vn = sqrt(world_vx * world_vx + world_vy * world_vy);
    if (vn > MAX_LINEAR_SPEED) {
        world_vx *= MAX_LINEAR_SPEED / vn;
        world_vy *= MAX_LINEAR_SPEED / vn;
    }

    omega_cmd = omega + alpha * dt;
    if (omega_cmd > MAX_ANGULAR_SPEED) omega_cmd = MAX_ANGULAR_SPEED;
    if (omega_cmd < -MAX_ANGULAR_SPEED) omega_cmd = -MAX_ANGULAR_SPEED;

    remaining = path->total_length - path->arc_length[nearest];
    end_dist = sqrt((path->p3.x - pos[0]) * (path->p3.x - pos[0]) +
                    (path->p3.y - pos[1]) * (path->p3.y - pos[1]));

    done = (end_dist < STOP_DISTANCE &&
            remaining < 0.10 &&
            fabs(yaw_err) < STOP_YAW_ERROR);

    if (done) {
        world_vx = 0.0;
        world_vy = 0.0;
        omega_cmd = 0.0;
    }

    result->world_vx = world_vx;
    result->world_vy = world_vy;
    result->omega = omega_cmd;
    result->nearest_index = nearest;
    result->lookahead_index = lookahead;
    result->distance_to_end = end_dist;
    result->remaining_length = remaining;
    result->error_x = error[0];
    result->error_y = error[1];
    result->error_yaw = error[2];
    result->final_yaw_error = yaw_err;
    result->done = done;
}
