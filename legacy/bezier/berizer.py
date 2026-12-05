import numpy as np
import matplotlib.pyplot as plt


def cubic_bezier(P0, P1, P2, P3, t):
    """
    计算三次贝塞尔曲线上的点

    P(t) =
        (1-t)^3 P0
        + 3(1-t)^2 t P1
        + 3(1-t)t^2 P2
        + t^3 P3
    """

    P = (
        (1 - t) ** 3 * P0
        + 3 * (1 - t) ** 2 * t * P1
        + 3 * (1 - t) * t ** 2 * P2
        + t ** 3 * P3
    )

    return P




if __name__ == "__main__":

    # ==============================
    # 1. 定义四个控制点
    # ==============================

    P0 = np.array([0.0, 0.0])
    P1 = np.array([2.0, 0.0])
    P2 = np.array([4.0, 4.0])
    P3 = np.array([6.0, 4.0])

    print("========== 控制点 ==========")

    print("P0 =", P0)
    print("P1 =", P1)
    print("P2 =", P2)
    print("P3 =", P3)

    # ==============================
    # 2. 从 t=0 变化到 t=1
    # ==============================

    t_values = np.linspace(0.0, 1.0, 100)

    curve = []

    # ==============================
    # 3. 计算曲线上的每一个点
    # ==============================

    for t in t_values:

        point = cubic_bezier(
            P0,
            P1,
            P2,
            P3,
            t
        )

        curve.append(point)

    curve = np.array(curve)

    # ==============================
    # 4. 检查几个典型位置
    # ==============================

    print()
    print("========== 参数 t 验证 ==========")

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:

        point = cubic_bezier(
            P0,
            P1,
            P2,
            P3,
            t
        )

        print(
            f"t = {t:.2f}",
            "位置 =",
            point
        )

    # ==============================
    # 5. 验证起点
    # ==============================

    start = cubic_bezier(
        P0,
        P1,
        P2,
        P3,
        0.0
    )

    print()
    print("========== 起点验证 ==========")

    print("计算结果：", start)
    print("理论结果：", P0)

    # ==============================
    # 6. 验证终点
    # ==============================

    end = cubic_bezier(
        P0,
        P1,
        P2,
        P3,
        1.0
    )

    print()
    print("========== 终点验证 ==========")

    print("计算结果：", end)
    print("理论结果：", P3)

    # ==============================
    # 7. 控制点整理
    # ==============================

    control_points = np.array([
        P0,
        P1,
        P2,
        P3
    ])

    # ==============================
    # 8. 绘图
    # ==============================

    plt.figure(figsize=(8, 6))

    # 贝塞尔曲线
    plt.plot(
        curve[:, 0],
        curve[:, 1],
        linewidth=2,
        label="Bezier Curve"
    )

    # 控制多边形
    plt.plot(
        control_points[:, 0],
        control_points[:, 1],
        "o--",
        label="Control Points"
    )

    # 给控制点加名字
    for i, P in enumerate(control_points):

        plt.text(
            P[0] + 0.1,
            P[1] + 0.1,
            f"P{i}"
        )

    plt.xlabel("X")
    plt.ylabel("Y")

    plt.title(
        "Basic Cubic Bezier Curve"
    )

    plt.axis("equal")

    plt.grid()

    plt.legend()

    plt.show()