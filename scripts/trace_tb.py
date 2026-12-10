#!/usr/bin/env python
"""Trace specific scalar tags across iterations."""
import sys
from tensorboard.backend.event_processing import event_accumulator

def main(path, tags):
    ea = event_accumulator.EventAccumulator(path, size_guidance={event_accumulator.SCALARS: 0})
    ea.Reload()
    for t in tags:
        if t not in ea.Tags()["scalars"]:
            print(f"[missing] {t}")
            continue
        evs = ea.Scalars(t)
        print(f"\n=== {t} (n={len(evs)}) ===")
        # sample every 50 iters
        n = len(evs)
        idxs = list(range(0, n, 50)) + [n-1]
        for i in idxs:
            if i < n:
                print(f"  it={evs[i].step:4d}  v={evs[i].value:.5g}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","))
