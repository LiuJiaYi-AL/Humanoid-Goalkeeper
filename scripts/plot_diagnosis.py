"""Plot key goalkeeper training metrics for diagnosis."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOG_DIR = "/home/liujiayi/Humanoid-Goalkeeper/logs/himppo/goalkeeper_2.0/20260913_153041_goalkeeper"
OUT = "/home/liujiayi/Humanoid-Goalkeeper/logs/himppo/goalkeeper_2.0/diagnosis.png"

ea = EventAccumulator(LOG_DIR, size_guidance={"scalars": 0})
ea.Reload()

def series(tag):
    es = ea.Scalars(tag)
    return [e.step for e in es], [e.value for e in es]

def smooth(y, k=15):
    if len(y) < k:
        return y
    import numpy as np
    return list(np.convolve(y, np.ones(k)/k, mode="valid"))

tags_left = [
    ("Train/mean_reward", "Train/mean_reward (total)"),
    ("Train/mean_raw_reward", "Train/mean_raw_reward (task+penalty, no AMP)"),
    ("Train/mean_amp_reward", "Train/mean_amp_reward (style imitation)"),
    ("Train/mean_episode_length", "Train/mean_episode_length (max=399)"),
    ("Episode/success", "Episode/success (catch success rate)"),
    ("Episode/stopball", "Episode/stopball"),
    ("Episode/eereach", "Episode/eereach"),
    ("Policy/mean_noise_std", "Policy/mean_noise_std (action std)"),
    ("Episode/dof_vel_limits", "Episode/dof_vel_limits penalty"),
    ("Episode/torque_limits", "Episode/torque_limits penalty"),
    ("Episode/smoothness", "Episode/smoothness penalty"),
    ("Episode/postlinvel", "Episode/postlinvel (instability after contact)"),
]

fig, axes = plt.subplots(4, 3, figsize=(16, 12))
for ax, (tag, label) in zip(axes.flat, tags_left):
    try:
        x, y = series(tag)
        ax.plot(x, y, alpha=0.25, color="C0", lw=0.8)
        ys = smooth(y, 15)
        xs = x[:len(ys)]
        ax.plot(xs, ys, color="C1", lw=1.6, label="smoothed")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("iteration")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    except Exception as e:
        ax.text(0.5, 0.5, f"err: {e}", ha="center")
fig.suptitle("Goalkeeper HIMPPO+AMP run 20260913_153041 — diagnosis", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(OUT, dpi=110)
print("saved:", OUT)
