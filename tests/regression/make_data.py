#!/usr/bin/env python3
"""
Create the small input files of the regression tests in $REGDATA/data from the
full datasets (run once, on a login node; documents where the inputs come from).

  python make_data.py <REGDATA> <source.yaml>

<source.yaml> lists the source files:

  stats:                       # normalization statistics (only infos/ is copied)
    <name>: <normalized dataset .h5>
  barnes_hut:                  # PEPC (Barnes-Hut) references, first nSteps steps
    <name>: <Reference_bh_*.h5>
  nSteps: 8
  copy:                        # files copied unchanged (checkpoints, training data)
    <target path relative to REGDATA>: <source file>

Evaluation only reads infos/output_mean and infos/output_std from data.dataFile,
so a file with the infos/ group of the training dataset is enough. The PEPC
references are cut to the steps the test cases run (initial particles at step 0,
fields and trajectories up to T/dt + 1).
"""
import os
import shutil
import sys

import h5py
import yaml


def copy_stats(src, dst):
    with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
        fi.copy(fi["infos"], fo, name="infos")
        fo.attrs["source"] = os.path.abspath(src)


def cut_barnes_hut(src, dst, n_steps):
    with h5py.File(src, "r") as fi, h5py.File(dst, "w") as fo:
        for key in ("pos_bh", "vel_bh", "Eout_bh"):
            d = fi[key]
            fo.create_dataset(key, data=d[:n_steps], chunks=(1,) + d.shape[1:])
        fo.attrs["source"] = os.path.abspath(src)
        fo.attrs["nSteps"] = n_steps


def main():
    regdata, source = sys.argv[1], sys.argv[2]
    with open(source) as f:
        src = yaml.safe_load(f)
    out = os.path.join(regdata, "data")
    os.makedirs(out, exist_ok=True)
    for name, path in (src.get("stats") or {}).items():
        copy_stats(path, os.path.join(out, f"{name}.h5"))
        print("stats", name, "<-", path)
    n = int(src.get("nSteps", 8))
    for name, path in (src.get("barnes_hut") or {}).items():
        cut_barnes_hut(path, os.path.join(out, f"{name}.h5"), n)
        print("barnes_hut", name, f"(first {n} steps) <-", path)
    for target, path in (src.get("copy") or {}).items():
        dst = os.path.join(regdata, target)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(path, dst)
        print("copy", target, "<-", path)


if __name__ == "__main__":
    main()
