"""Part 2 report Figure 3 and Table 2 numbers, from the eval.csv logs of the six trials.

    python3 plot_part2.py             -> data/fig3_errors.png
                                         and the Table 2 numbers printed in the terminal

Figure 3: position error vs elapsed simulation time for Goal B: default PF and the two modified PFs.

Position error = Euclidean distance between the estimated pose (loc_x, loc_y) and the ground truth
(gt_x, gt_y) at each eval.csv sample. Time 0 (and the start of the error statistics) is the moment
the robot starts moving, so that the idle time before sending the goal, which differs between
trials, does not dilute the mean error. The map is read from arena.pgm directly (no ROS needed).
"""

import os
import re

import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "data")

# trial folders inside data/ -- edit if you rename them
RUNS = {
    "A_odom": "part2_1_rawsensor_A",
    "B_odom": "part2_2_rawsensor_B",
    "A_pf": "part2_3_pfdefault_A",
    "B_pf": "part2_4_pfdefault_B",
    "B_param1": "part2_5_pfparam1_B",
    "B_param2": "part2_6_pfparam2_B",
}
LABELS = {
    "odom": "Odometry only",
    "pf": "Default PF",
    "B_param1": "PF, num_particles = 5",
    "B_param2": r"PF, alpha_rot = 0.01",
}
MOVING_SPEED = 0.02  # m/s of ground truth: the robot has started moving
ROBOT_HALF = (0.25, 0.125)  # half length / half width of the chassis [m], for the clearance check

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8})


# ---------------------------------------------------------------- data


def load_csv(path):
    lines = open(path).read().strip().splitlines()
    headers = [h.strip() for h in lines[0].split(",") if h.strip()]
    rows = np.array([[float(v) for v in l.split(",") if v.strip()] for l in lines[1:] if l.strip()])
    return {h: rows[:, i] for i, h in enumerate(headers)}


def load_goal(folder):
    """goal (x, y) from goal.txt, the output of `ros2 topic echo /goal_pose`"""
    text = open(os.path.join(folder, "goal.txt")).read().split("position:")[1]
    return (float(re.search(r"x:\s*([-\d.e]+)", text).group(1)), float(re.search(r"y:\s*([-\d.e]+)", text).group(1)))


def load_run(name):
    folder = os.path.join(DATA, RUNS[name])
    d = load_csv(os.path.join(folder, "eval.csv"))
    t = d["stamp"] - d["stamp"][0]

    # start of motion: first sample where the ground truth moves faster than MOVING_SPEED
    speed = np.hypot(np.diff(d["gt_x"]), np.diff(d["gt_y"])) / np.maximum(np.diff(t), 1e-6)
    moving = np.nonzero(speed > MOVING_SPEED)[0]
    i0 = moving[0] if len(moving) else 0

    d = {k: v[i0:] for k, v in d.items()}
    d["t"] = d["stamp"] - d["stamp"][0]
    d["err"] = np.hypot(d["loc_x"] - d["gt_x"], d["loc_y"] - d["gt_y"])
    d["goal"] = load_goal(folder)
    return d


def load_map():
    """occupied cell centres of arena.pgm, in map coordinates"""
    yaml = open(os.path.join(HERE, "arena.yaml")).read()
    res = float(re.search(r"resolution:\s*([\d.]+)", yaml).group(1))
    origin = [float(v) for v in re.search(r"origin:\s*\[([^\]]+)\]", yaml).group(1).split(",")]
    raw = open(os.path.join(HERE, "arena.pgm"), "rb").read()
    m = re.match(rb"P5\s+(?:#.*\s+)*(\d+)\s+(\d+)\s+(\d+)\s", raw)
    w, h, _ = map(int, m.groups())
    img = np.frombuffer(raw[m.end() :], dtype=np.uint8)[: w * h].reshape(h, w)
    rows, cols = np.nonzero(img < 10)
    return np.column_stack([origin[0] + (cols + 0.5) * res, origin[1] + (h - 1 - rows + 0.5) * res])


def min_clearance(d, walls):
    """smallest distance between the chassis rectangle (ground truth pose) and a wall cell centre"""
    best = np.inf
    for x, y, th in zip(d["gt_x"][::2], d["gt_y"][::2], d["gt_th"][::2]):
        dx, dy = walls[:, 0] - x, walls[:, 1] - y
        c, s = np.cos(th), np.sin(th)
        bx, by = c * dx + s * dy, -s * dx + c * dy
        best = min(
            best, np.hypot(np.maximum(np.abs(bx) - ROBOT_HALF[0], 0), np.maximum(np.abs(by) - ROBOT_HALF[1], 0)).min()
        )
    return best


# ---------------------------------------------------------------- figures


def figure3(runs):
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    for name, color in (("B_pf", "C0"), ("B_param1", "C1"), ("B_param2", "C2")):
        d = runs[name]
        ax.plot(d["t"], d["err"], color=color, lw=1.2, label=LABELS.get(name, LABELS["pf"]))
    ax.set_xlabel("elapsed simulation time since the robot started moving [s]")
    ax.set_ylabel("position error [m]")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    runs = {name: load_run(name) for name in RUNS}
    walls = load_map()
    os.makedirs(OUT, exist_ok=True)

    print("Table 2 (errors from the start of motion to the end of the log)")
    print(
        f"{'trial':10s} {'folder':24s} {'mean [m]':>9s} {'max [m]':>8s} {'final GT->goal [m]':>19s} {'min clearance [m]':>18s}"
    )
    for name, d in runs.items():
        goal_dist = np.hypot(d["gt_x"][-1] - d["goal"][0], d["gt_y"][-1] - d["goal"][1])
        print(
            f"{name:10s} {RUNS[name]:24s} {d['err'].mean():9.3f} {d['err'].max():8.3f} "
            f"{goal_dist:19.3f} {min_clearance(d, walls):18.3f}"
        )
    print("(goal reached / collision: from your notes; clearance ~0 suggests contact)")

    figure3(runs).savefig(os.path.join(OUT, "fig3_errors.png"), dpi=200)
    print(f"saved {os.path.join(OUT, 'fig3_errors.png')}")
