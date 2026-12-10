#!/usr/bin/env python
"""Quick tensorboard inspection utility."""
import sys
from tensorboard.backend.event_processing import event_accumulator

def main(path):
    ea = event_accumulator.EventAccumulator(
        path,
        size_guidance={
            event_accumulator.SCALARS: 0,
            event_accumulator.TENSORS: 0,
        },
    )
    ea.Reload()
    tags = ea.Tags()
    print("=== SCALAR TAGS ===")
    for t in sorted(tags["scalars"]):
        print(" ", t)
    print()
    print("=== SCALAR SUMMARY (first / last / min / max) ===")
    for t in sorted(tags["scalars"]):
        evs = ea.Scalars(t)
        xs = [e.step for e in evs]
        ys = [e.value for e in evs]
        if not ys:
            continue
        print(f"[{t}]  n={len(ys)}  step0={xs[0]} stepN={xs[-1]}")
        print(f"    first={ys[0]:.5g}  last={ys[-1]:.5g}  min={min(ys):.5g}  max={max(ys):.5g}")
        # print a few sampled points
        n = len(ys)
        idxs = sorted(set([0, n//8, n//4, 3*n//8, n//2, 5*n//8, 3*n//4, 7*n//8, n-1]))
        sample = ", ".join(f"({xs[i]},{ys[i]:.4g})" for i in idxs)
        print(f"    samples: {sample}")

if __name__ == "__main__":
    main(sys.argv[1])
