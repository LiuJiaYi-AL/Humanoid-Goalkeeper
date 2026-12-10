"""Filter a recorded-balls .pt to keep only trajectories whose landing falls in
selected keeper style windows.

Loads a .pt produced by record_kicked_balls.py (or convert_kicker_npz_to_pt.py),
recomputes each trajectory's release frame (first speed burst, matching the env's
_load_recorded_balls), predicts the landing at the keeper plane, classifies it
into one of the six style windows, and keeps only the requested regions. The
output .pt has the same format/metadata, just fewer trajectories.

Use --keeper_xy 0,0 to match training with --keeper_at_origin (keeper on the
goal plane). The env will re-classify on load with its own keeper placement, so
this script must use the same keeper_xy the env will use, otherwise the env
drops trajectories this script kept.

Example (keep only hand regions 0,1):
  python scripts/filter_recorded_balls_by_region.py \
    --input ~/Humanoid-Goalkeeper/logs/kicked_balls_from_kickvs_gk.pt \
    --output ~/Humanoid-Goalkeeper/logs/kicked_balls_hand_only.pt \
    --regions 0,1 --keeper_xy 0,0
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

import goalkeeper.tasks  # noqa: F401 (ensures cfg import path)
from goalkeeper.tasks.direct.goalkeeper.goalkeeper_env_cfg import (
    classify_recorded_trajectories,
    recorded_release_index,
)

STYLE_NAMES = ("lefthand", "righthand", "leftjump", "rightjump", "leftstep", "rightstep")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="Source .pt (record_kicked_balls / converter output).")
    p.add_argument("--output", required=True, help="Filtered .pt output path.")
    p.add_argument("--regions", type=str, default="0,1",
                    help="Comma-separated region ids to KEEP (0-5). Default '0,1' = hand only.")
    p.add_argument("--keeper_xy", type=str, default="0,0",
                    help="Keeper stand point 'x,y' (m, keeper-local). Must match the "
                         "training/play flag: '0,0' for --keeper_at_origin. Default '0,0'.")
    p.add_argument("--catch_height", type=float, default=1.0,
                    help="Catch height (m) for landing classification. Default 1.0 (env default).")
    args = p.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"[ERROR] Input not found: {args.input}")
    keep_regions = {int(s) for s in args.regions.split(",") if s.strip()}
    unknown = [r for r in keep_regions if not 0 <= r <= 5]
    if unknown:
        sys.exit(f"[ERROR] Unknown region ids {unknown}; must be 0..5")
    kx_s, ky_s = (float(v) for v in args.keeper_xy.split(","))
    keeper_xy = (kx_s, ky_s)

    data = torch.load(args.input, map_location="cpu", weights_only=False)
    trajs = data.get("trajectories")
    if not trajs:
        sys.exit("[ERROR] No trajectories in input .pt")

    # Release frame matches env _load_recorded_balls (first speed burst).
    idxs = [recorded_release_index(t["vel"]) for t in trajs]
    pos = torch.stack([t["pos"][i] for t, i in zip(trajs, idxs)])
    vel = torch.stack([t["vel"][i] for t, i in zip(trajs, idxs)])

    regions, landing = classify_recorded_trajectories(pos, vel, keeper_xy, args.catch_height)

    import collections
    all_counts = dict(collections.Counter(regions.tolist()))
    print(f"[INFO] Input: {len(trajs)} trajectories")
    print(f"[INFO] Landing region distribution (all):")
    for r in sorted(all_counts):
        name = "outside" if r < 0 else STYLE_NAMES[r]
        print(f"[INFO]   {name:>10s}: {all_counts[r]}")

    keep_mask = torch.zeros(len(trajs), dtype=torch.bool)
    for r in keep_regions:
        keep_mask = keep_mask | (regions == r)
    kept_trajs = [trajs[i] for i in range(len(trajs)) if bool(keep_mask[i])]
    kept_regions = regions[keep_mask]

    print(f"[INFO] Keeping regions {sorted(keep_regions)} ({[STYLE_NAMES[r] for r in sorted(keep_regions)]})")
    print(f"[INFO] Kept: {len(kept_trajs)} / {len(trajs)}")
    kept_counts = dict(collections.Counter(kept_regions.tolist()))
    for r in sorted(kept_counts):
        print(f"[INFO]   {STYLE_NAMES[r]:>10s}: {kept_counts[r]}")

    if not kept_trajs:
        sys.exit("[ERROR] No trajectories kept. Check --regions / --keeper_xy.")

    out = dict(data)
    out["trajectories"] = kept_trajs
    out["num_trajectories"] = len(kept_trajs)
    out["note"] = (out.get("note", "") + f" | filtered to regions {sorted(keep_regions)} "
                   f"with keeper_xy={keeper_xy} catch_height={args.catch_height}.")
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    torch.save(out, args.output)
    print(f"[INFO] Saved {len(kept_trajs)} trajectories -> {args.output}")
    print(f"[INFO] Train with: --ball_trajectory_file {args.output} --keeper_at_origin"
          + ("" if keeper_xy == (0.0, 0.0) else f" --recorded_ball_start_x {keeper_xy[0]}"))


if __name__ == "__main__":
    main()
