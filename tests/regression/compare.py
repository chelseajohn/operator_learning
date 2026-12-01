#!/usr/bin/env python3
"""
Compare a regression run with the baseline and check the physics bounds.

  python compare.py <run dir> <baseline dir> [--checks checks.yaml]

For every case directory of <run dir>:
  1. Baseline comparison of the diagnostics (diagnostics/*.npz, except timings) and of
     the particle output (*.h5): maximum relative difference max|a-b| / max|b| per
     quantity. Reference solvers (ref_*.npz, Reference_*.h5) must agree within
     tol.reference, NEOPIC (pred_*.npz, Inference_*.h5) within tol.neopic.
  2. Physics bounds (checks.yaml, per case): relative total-energy drift
     max|E(t) - E(0)| / |E(0)| of NEOPIC and of the reference, and the relative
     deviation max|Ep_pred - Ep_ref| / max|Ep_ref| of the NEOPIC field energy from
     the reference. These do not depend on the baseline and stay meaningful when the
     baseline is regenerated.
  3. Training case (directory with train.log): final validation error below the bound
     and the training loss decreasing.
Prints a table and exits with 1 if any check fails.
"""
import argparse
import glob
import os
import re
import sys

import h5py
import numpy as np
import yaml

SKIP = {"time_acc_ms"}


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return np.inf
    if np.array_equal(a, b):
        return 0.0
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def read_quantities(path):
    out = {}
    if path.endswith(".npz"):
        d = np.load(path)
        for k in d.files:
            if k not in SKIP and d[k].dtype.kind in "fiu" and d[k].ndim > 0:
                out[k] = d[k]
    else:
        with h5py.File(path, "r") as f:
            def visit(k, obj):
                if isinstance(obj, h5py.Dataset):
                    out[k] = obj[()]
            f.visititems(visit)
    return out


def drift(e):
    e = np.asarray(e, dtype=np.float64)
    return float(np.max(np.abs(e - e[0])) / abs(e[0]))


def parse_training(log):
    text = open(log).read()
    train = [float(x) for x in re.findall(r"Train Epoch \d+: AvgLoss=([0-9.eE+-]+)", text)]
    err = [float(x) for x in re.findall(r"TestError=([0-9.eE+-]+)%", text)]
    return train, err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("baseline")
    p.add_argument("--checks", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "checks.yaml"))
    a = p.parse_args()
    with open(a.checks) as f:
        checks = yaml.safe_load(f)
    tol = checks["tol"]
    failed = []

    def report(case, what, value, bound):
        if bound is None:
            print(f"  ----  {what:<44s} {value:10.3e}  (no bound)")
            return
        ok = value <= bound
        print(f"  {'PASS' if ok else 'FAIL'}  {what:<44s} {value:10.3e}  (<= {bound:.1e})")
        if not ok:
            failed.append(f"{case}: {what}")

    for case in sorted(d for d in os.listdir(a.run) if os.path.isdir(os.path.join(a.run, d))):
        rdir, bdir = os.path.join(a.run, case), os.path.join(a.baseline, case)
        print(f"== {case}")
        c = (checks.get("cases") or {}).get(case, {})

        # training case
        if os.path.exists(os.path.join(rdir, "train.log")):
            train, err = parse_training(os.path.join(rdir, "train.log"))
            if not err or len(train) < 2:
                print("  FAIL  no complete training (see train.log)")
                failed.append(f"{case}: no training output")
                continue
            report(case, "final validation error [%]", err[-1], c.get("maxValError"))
            report(case, "final/first training loss", train[-1] / train[0], c.get("maxLossRatio"))
            continue

        files = sorted(glob.glob(f"{rdir}/diagnostics/*.npz") + glob.glob(f"{rdir}/*.h5"))
        if not files:
            print("  FAIL  no output (see eval.log)")
            failed.append(f"{case}: no output")
            continue

        # 1. baseline comparison
        for fr in files:
            name = os.path.relpath(fr, rdir)
            fb = os.path.join(bdir, name)
            kind = "reference" if os.path.basename(name).lower().startswith(("ref_", "reference_")) else "neopic"
            if not os.path.exists(fb):
                print(f"  FAIL  {name}: missing in baseline")
                failed.append(f"{case}: {name} missing in baseline")
                continue
            qr, qb = read_quantities(fr), read_quantities(fb)
            missing = sorted(set(qb) - set(qr))
            if missing:
                print(f"  FAIL  {name}: quantities missing: {missing}")
                failed.append(f"{case}: {name} quantities missing")
            diffs = {k: rel(qr[k], qb[k]) for k in qr if k in qb}
            worst = max(diffs, key=diffs.get)
            report(case, f"{name} vs baseline (max: {worst})", diffs[worst], tol[kind])

        # 2. physics bounds
        pred = glob.glob(f"{rdir}/diagnostics/pred_*.npz")
        ref = glob.glob(f"{rdir}/diagnostics/ref_*.npz")
        if pred and ref:
            dp, dr = np.load(pred[0]), np.load(ref[0])
            report(case, "NEOPIC energy drift", drift(dp["energy"]), c.get("maxEnergyDriftNeopic"))
            report(case, "reference energy drift", drift(dr["energy"]), c.get("maxEnergyDriftRef"))
            report(case, "NEOPIC vs reference field energy", rel(dp["Ep"], dr["Ep"]), c.get("maxFieldEnergyDev"))

    print()
    if failed:
        print(f"FAILED ({len(failed)}):")
        for f in failed:
            print("  " + f)
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
