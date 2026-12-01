#!/usr/bin/env python3
"""
Download the regression-test data (checkpoints, inputs, baselines) from the Hugging Face
dataset repository into REGDATA, if it is not there yet. Run it on a machine with internet
(on JURECA: a login node; compute nodes have no internet).

  python tests/regression/fetch_data.py [REGDATA]

REGDATA defaults to $REGDATA or ~/.cache/neopic_regression. The revision is pinned below
(override with NEOPIC_REGDATA_REVISION) so that the code and the baseline stay consistent.
"""
import os
import sys

from huggingface_hub import snapshot_download

REPO_ID = "NEOPIC-framework/neopic-regression"
REVISION = os.environ.get("NEOPIC_REGDATA_REVISION", "35591798c121491cffcdb64dd14c2f5ffa801153")


def main():
    regdata = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
        "REGDATA", os.path.expanduser("~/.cache/neopic_regression"))
    path = snapshot_download(repo_id=REPO_ID, repo_type="dataset", revision=REVISION, local_dir=regdata)
    print(f"regression data ({REPO_ID}@{REVISION}) in {path}")


if __name__ == "__main__":
    main()
