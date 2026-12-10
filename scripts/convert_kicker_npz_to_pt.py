"""Convert play_multi.py --record_trajectories npz files into a keeper-local .pt.

Pipeline per trajectory:
  1. Extract the release frame (first speed burst's local max, NOT global argmax).
  2. Rotate kicker env-local -> keeper-local (90 deg about z, includes y flip).
  3. (Optional) pre-filter by predicted landing in one of the 6 style windows.
  4. Save a .pt with ball/ground physics metadata so the keeper env auto-aligns.

The env re-classifies each trajectory's style from the actual landing point at
load time, so we do NOT store a region label (it would be ignored).

Example:
  python scripts/convert_kicker_npz_to_pt.py \
    --input_dir ~/HumanoidSoccer/logs/rsl_rl/g1_flat/2026-11-03_22-44-35_point/trajectories \
    --output ~/Humanoid-Goalkeeper/logs/kicked_balls_from_npz.pt
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch

# Must match cosoccer kick_vs_gk_env_cfg.KEEPER_OFFSET_Y.
KEEPER_OFFSET_Y = -5.0
KEEPER_PLANE_X = 0.1
GRAVITY = 9.81

# Six keeper style windows (id, y_min, y_max, z_min, z_max).
STYLE_WINDOWS = (
    (0, 0.2, 1.2, 0.4, 1.2),    # lefthand
    (1, -1.2, -0.2, 0.4, 1.2),  # righthand
    (2, 0.0, 1.0, 1.2, 1.6),    # leftjump
    (3, -1.0, 0.0, 1.2, 1.6),   # rightjump
    (4, 0.2, 1.2, 0.1, 0.3),    # leftstep
    (5, -1.2, -0.2, 0.1, 0.3),  # rightstep
)
STYLE_NAMES = ("lefthand", "righthand", "leftjump", "rightjump", "leftstep", "rightstep")

# Cosoccer recording physics (soccer.usda).
SOCCER_BALL_MASS = 0.4
SOCCER_BALL_RADIUS = 0.11
SOCCER_GROUND_RESTITUTION = 0.8
SOCCER_GROUND_STATIC_FRICTION = 1.0
SOCCER_GROUND_DYNAMIC_FRICTION = 1.0


def find_release_frame(speeds: np.ndarray, speed_threshold: float, window: int) -> int | None:
    """Index of the kick-release frame: first speed burst's local max.

    The ball is stationary before the kick, then the foot drives it over a few
    frames (speed 0 -> ~10 m/s), then the foot separates and the ball free-flights
    (speed peaks, then decays under gravity). We find the first frame whose speed
    exceeds speed_threshold (start of the kick), then take argmax speed within the
    next `window` frames (the release peak). This avoids later ground-bounce peaks
    that fooled the env's global argmax.
    """
    above = np.where(speeds > speed_threshold)[0]
    if len(above) == 0:
        return None
    i0 = int(above[0])
    i1 = min(len(speeds), i0 + window)
    return i0 + int(np.argmax(speeds[i0:i1]))


def env_local_to_keeper(pos_env: np.ndarray, vel_env: np.ndarray):
    """Rotate kicker env-local (x,y,z) into keeper-local (x,y,z).

    Keeper sits at env-local (0, KEEPER_OFFSET_Y) with yaw +90 deg about z, so its
    local +X points along env +Y. Mapping (matches record_kicked_balls.py):
      kx = by - KEEPER_OFFSET_Y ; ky = -bx ; kz =  bz
      kvx = vy                  ; kvy = -vx ; kvz = vz
    """
    pos_k = np.stack([pos_env[:, 1] - KEEPER_OFFSET_Y, -pos_env[:, 0], pos_env[:, 2]], axis=-1)
    vel_k = np.stack([vel_env[:, 1], -vel_env[:, 0], vel_env[:, 2]], axis=-1)
    return pos_k, vel_k


def classify_landing(y_rel: float, z: float) -> int:
    """Keeper style id (0..5) for a landing (y_rel, z), or -1 if outside all windows."""
    for rid, y0, y1, z0, z1 in STYLE_WINDOWS:
        if min(y0, y1) <= y_rel <= max(y0, y1) and min(z0, z1) <= z <= max(z0, z1):
            return rid
    return -1


def predict_landing(pos_k: np.ndarray, vel_k: np.ndarray):
    """Gravity-only forward integration to the keeper plane x=KEEPER_PLANE_X.

    Returns (t, y_rel, z, valid). valid requires t > 0.02 and the ball actually
    heading toward the keeper (kvx < -0.5).
    """
    kx, ky, kz = float(pos_k[0]), float(pos_k[1]), float(pos_k[2])
    kvx, kvy, kvz = float(vel_k[0]), float(vel_k[1]), float(vel_k[2])
    if abs(kvx) < 1e-6:
        return 0.0, ky, kz, False
    t = (KEEPER_PLANE_X - kx) / kvx
    valid = (t > 0.02) and (kvx < -0.5)
    y_rel = ky + kvy * t
    z = kz + kvz * t - 0.5 * GRAVITY * t * t
    return t, y_rel, z, valid


def process_one(npz_path: str, speed_threshold: float, window: int,
                require_release_near_spawn: bool):
    """Return (traj_dict | None, release_env_y, release_env_z, release_speed, region).

    traj_dict has pos/vel as torch tensors (T, 3) in keeper-local, sliced from the
    release frame onward (so env's argmax picks index 0). region is the predicted
    keeper style id at the keeper plane, or -1.
    """
    a = np.load(npz_path, allow_pickle=True)
    pos_env = np.asarray(a["ball_pos_local"], dtype=np.float64)
    vel_env = np.asarray(a["ball_vel_local"], dtype=np.float64)
    dt = float(a["dt"]) if "dt" in a.files else 0.02
    speeds = np.linalg.norm(vel_env, axis=1)

    k = find_release_frame(speeds, speed_threshold, window)
    if k is None:
        return None, None, None, None, -2  # -2 = no kick detected

    rel_y_env = float(pos_env[k, 1])
    rel_z_env = float(pos_env[k, 2])
    rel_speed = float(speeds[k])

    # Sanity: release should be near spawn (env-local y in [-3, -0.5]) and off the
    # ground (z >= 0.11). If not, the extraction likely grabbed a bounce.
    if require_release_near_spawn:
        if not (-3.0 <= rel_y_env <= -0.5 and rel_z_env >= 0.11):
            return None, rel_y_env, rel_z_env, rel_speed, -3  # -3 = bad release frame

    # Slice from release onward, convert to keeper-local.
    pos_env_slice = pos_env[k:]
    vel_env_slice = vel_env[k:]
    pos_k, vel_k = env_local_to_keeper(pos_env_slice, vel_env_slice)

    # Truncate at the frame where the ball crosses the keeper plane (x <= 0.1).
    # Rationale: the env's loader picks the release frame as argmax(speed) over
    # the stored clip. In gravity-only free flight, speed decreases to the apex
    # then RISES again as the ball falls, so a clip that extends past the keeper
    # plane (or past the apex) has its max speed at a late frame, not at the
    # release. Truncating at the keeper-plane crossing (which here happens
    # before the apex, since the plane is ~3.6 m away and the ball is still
    # rising) keeps the release as the speed peak. This also matches
    # record_kicked_balls.py, which stops recording when the ball passes the
    # goal line. end_pos then becomes the keeper-plane crossing point, which is
    # exactly the landing used as the reward prior.
    x_k = pos_k[:, 0]
    cross = np.where(x_k <= KEEPER_PLANE_X)[0]
    if len(cross) > 0:
        end_idx = int(cross[0]) + 1  # include the crossing frame
    else:
        end_idx = len(pos_k)  # ball never reaches the plane in this recording
    pos_k = pos_k[:end_idx]
    vel_k = vel_k[:end_idx]

    # Predict landing at keeper plane and classify.
    _, y_rel, z_land, valid = predict_landing(pos_k[0], vel_k[0])
    region = classify_landing(y_rel, z_land) if valid else -1

    traj = {
        "pos": torch.from_numpy(pos_k).float(),
        "vel": torch.from_numpy(vel_k).float(),
        "dt": dt,
    }
    return traj, rel_y_env, rel_z_env, rel_speed, region


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_dir", required=True, help="Dir of serve_XXXXX.npz from play_multi.py.")
    p.add_argument("--output", required=True, help="Output .pt path.")
    p.add_argument("--release_speed_threshold", type=float, default=3.0,
                   help="Speed (m/s) defining the start of the kick (first frame above this).")
    p.add_argument("--release_window", type=int, default=10,
                   help="Steps after first contact to search for the release peak.")
    p.add_argument("--no_require_release_near_spawn", action="store_true",
                   help="Don't drop trajectories whose release frame is not near spawn.")
    p.add_argument("--no_filter", action="store_true",
                   help="Keep all trajectories (skip landing-window pre-filter). Env will filter on load.")
    p.add_argument("--ball_usd_path", type=str,
                   default=os.path.expanduser(
                       "~/HumanoidSoccer/source/whole_body_tracking/soccer/assets/soccer/soccer.usda"),
                   help="soccer.usda path to embed for env USD swap (empty to omit).")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "serve_*.npz")))
    if not files:
        sys.exit(f"[ERROR] No serve_*.npz under {args.input_dir}")
    print(f"[INFO] Scanning {len(files)} npz files in {args.input_dir}")

    trajectories = []
    n_no_kick = 0
    n_bad_release = 0
    n_filtered = 0
    region_counts = {i: 0 for i in range(6)}
    region_counts[-1] = 0
    release_speeds = []
    release_y_env = []

    for f in files:
        traj, rel_y, rel_z, rel_speed, region = process_one(
            f, args.release_speed_threshold, args.release_window,
            not args.no_require_release_near_spawn,
        )
        if region == -2:
            n_no_kick += 1
            continue
        if region == -3:
            n_bad_release += 1
            continue
        release_speeds.append(rel_speed)
        release_y_env.append(rel_y)
        region_counts[region] = region_counts.get(region, 0) + 1
        if not args.no_filter and region < 0:
            n_filtered += 1
            continue
        trajectories.append(traj)

    print(f"[INFO]   no kick detected (speed never > {args.release_speed_threshold}): {n_no_kick}")
    print(f"[INFO]   release frame not near spawn (dropped): {n_bad_release}")
    print(f"[INFO]   predicted-landing outside 6 style windows (dropped by pre-filter): {n_filtered}")
    print(f"[INFO]   kept: {len(trajectories)}")
    print("[INFO]   predicted-landing region distribution (all processed):")
    for rid in sorted(region_counts):
        name = "outside" if rid < 0 else STYLE_NAMES[rid]
        print(f"[INFO]     {name:>10s}: {region_counts[rid]}")
    if release_speeds:
        rs = np.array(release_speeds)
        ry = np.array(release_y_env)
        print(f"[INFO]   release speed (m/s): min={rs.min():.2f} max={rs.max():.2f} mean={rs.mean():.2f}")
        print(f"[INFO]   release env-local y (m): min={ry.min():.2f} max={ry.max():.2f} mean={ry.mean():.2f}")

    if not trajectories:
        sys.exit("[ERROR] No trajectories kept. Try --no_filter or --no_require_release_near_spawn.")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    meta = {
        "trajectories": trajectories,
        "dt": float(trajectories[0]["dt"]),
        "num_trajectories": len(trajectories),
        "frame": "keeper_local",
        "note": ("pos/vel are keeper-local (keeper at origin facing +X, ball from +X). "
                 "Each clip is sliced from the kick-release frame onward so the env's "
                 "argmax(speed) picks index 0. Converted from play_multi.py serve_*.npz."),
        "ball_mass": SOCCER_BALL_MASS,
        "ball_radius": SOCCER_BALL_RADIUS,
        "ground_restitution": SOCCER_GROUND_RESTITUTION,
        "ground_static_friction": SOCCER_GROUND_STATIC_FRICTION,
        "ground_dynamic_friction": SOCCER_GROUND_DYNAMIC_FRICTION,
    }
    if args.ball_usd_path and os.path.isfile(args.ball_usd_path):
        meta["ball_usd_path"] = os.path.abspath(args.ball_usd_path)
    else:
        print(f"[WARN] ball_usd_path not found: {args.ball_usd_path}; omitting (env keeps its own USD).")
    torch.save(meta, args.output)
    print(f"[INFO] Saved {len(trajectories)} trajectories -> {args.output}")
    print(f"[INFO] Use with: train_himppo.py --ball_trajectory_file {args.output}")


if __name__ == "__main__":
    main()
