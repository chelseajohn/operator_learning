# Regression tests

GPU regression tests of the PIC evaluation (`scripts/pic_eval`) and of training, run on
JURECA-DC. Every PR that changes the code should pass them; tick the box in the PR template.

## Quick start

Once: clone the repository and set up the environment (see `env/README.md`). Members of the
hai_1341 project can use the shared venv (the default of `env/setup_jureca.sh`); others create
their own on a login node and set `NEOPIC_VENV` to it in every shell:

```bash
bash env/create_venv.sh <venv path>
export NEOPIC_VENV=<venv path>
```

Then, for every PR (or whenever you want to check your code), on a JURECA login node from the
repository root:

```bash
SBATCH_ACCOUNT=<account> tests/regression/run.sh <data dir> <out dir>
```

and look at the end of `<out dir>.log`: `ALL PASSED`, or the list of failed checks. Put
`<data dir>` in the project space (about 5 GB), not in `$HOME`; it is downloaded the first time
and reused afterwards.

## Run

On a JURECA login node, from the repository root:

```bash
SBATCH_ACCOUNT=<account> tests/regression/run.sh <data dir> <out dir> [case ...]
```

If `<data dir>` does not hold the test data yet, `run.sh` first downloads it from Hugging Face
([NEOPIC-framework/neopic-regression](https://huggingface.co/datasets/NEOPIC-framework/neopic-regression),
about 5 GB; `fetch_data.py`, pinned revision), since compute nodes have no internet. It then
submits itself to SLURM and runs all cases (about 5 min on one A100, plus queueing) with the code
of the repository root in the environment of `env/setup_jureca.sh`. It writes
`<out dir>/<case>/`, `<out dir>/environment.txt` and the log `<out dir>.log`, and compares with
the baseline of that environment (`<data dir>/baseline/$NEOPIC_ENV_TAG`). The end of the log
shows `ALL PASSED` or the failed checks. To run selected cases, list them (`wl2d_pif train`).
To compare again: `python tests/regression/compare.py <out dir> <data dir>/baseline/stages2026`.

## Cases

| case | test | particles | reference | NEOPIC checkpoint |
|---|---|---|---|---|
| `wl2d_pif` | 2D weak Landau, with particle output | 800k | PIF | `wl2d_2pi.pt` |
| `cyc2d_bh`, `cyc2d_bh_v0` | 2D cyclotron (`v0AtMinusHalf` false/true), with particle output | 1M | Barnes–Hut (PEPC) | `cyc2d_2pi.pt` |
| `wl3d_bh`, `wl3d_bh_save` | 3D weak Landau, without/with particle output | 164k | Barnes–Hut (PEPC) | `mini3d_paper.pt` |
| `penning3d_pic`, `penning3d_pic_save` | 3D Penning trap, without/with particle output | 164k | PIC | `mini3d_paper.pt` |
| `implicit1d_pif` | 1D weak Landau, implicit (Newton–GMRES), with particle output | 100k | PIF | `implicit1d_paper.pt` |
| `train` | training check: 5 epochs, 2D weak Landau | 50k | – | – |

All evaluations run NEOPIC in FP32 (`tf32: false`).

## Checks (`compare.py`, bounds in `checks.yaml`)

1. **Baseline:** all diagnostics and particle output agree with the baseline: reference solvers
   within `tol.reference`, NEOPIC within `tol.neopic` (maximum relative difference per quantity).
2. **Physics:** energy drift of NEOPIC and of the reference, and the deviation of the NEOPIC field
   energy from the reference, below the bounds of each case. These do not depend on the baseline.
3. **Training:** final validation error below the bound and decreasing training loss. The loss
   curve is not compared with the baseline (GPU training is not bitwise reproducible).

## If a check fails

1. Look at the failed case: `<out dir>/<case>/eval.log` (or `train.log` for `train`) for errors,
   and the values in the log of `compare.py` (which quantity, how large the difference is).
2. Compare `<out dir>/environment.txt` with `<data dir>/baseline/<environment>/environment.txt`:
   a changed module, package or driver can explain small differences.
3. If the code change was not meant to change the results, fix the code. If it was (new
   numerics, new checkpoints), explain the differences in the PR and update the baseline in a
   PR of its own (below).

## Test data (`<data dir>`)

| path | content |
|---|---|
| `checkpoints/` | fixed NEOPIC checkpoints; `training_runs/` holds the configs and logs of `wl2d_2pi.pt`, `cyc2d_2pi.pt` |
| `data/stats_*.h5` | normalization statistics (`infos/` of the training datasets) |
| `data/bh_*.h5` | first 8 steps of the PEPC references |
| `training/` | dataset of the training check |
| `baseline/<environment>/` | baseline outputs and `environment.txt` for each software environment |

`wl2d_2pi.pt` and `cyc2d_2pi.pt` were trained with the code of main (2π position scaling); the 3D
and 1D checkpoints are the paper models (6.28 scaling, 5e-4 relative difference to 2π; the mode
permute only affected 2D). `make_data.py` (kept for reference) created the data files from the
full datasets; the dataset card describes the originals.

## Environment

`env/setup_jureca.sh` (see `env/README.md`) loads the modules and the venv and sets
`NEOPIC_ENV_TAG`, which selects the baseline; another environment script can be given with
`ENVSCRIPT`. `environment.txt` records the code commit, GPU, driver, torch/CUDA/cuDNN/CuPy
versions, modules and `pip freeze`, so a failure can be traced to a code or an environment change.

## Updating the baseline

Only in a PR of its own, when the results change on purpose (new checkpoints, a deliberate
change of the numerics) or for a new environment (e.g. a new Stages):

1. run the tests and check that the physics checks pass and the differences are explained;
2. write the new baseline: `run.sh <data dir> <data dir>/baseline/<environment>` (the
   comparison is skipped);
3. upload it as a new revision of the Hugging Face dataset
   and pin that revision in `fetch_data.py`. Upload only the data, not the run logs and configs
   (they contain local paths):
   `hf upload NEOPIC-framework/neopic-regression <data dir> . --repo-type dataset --exclude "baseline/**/config.yaml" "baseline/**/eval.log" "baseline/**/*.md" "baseline/**/*.png" "baseline/**/*.pt"`;
4. say in the PR why the baseline changed.
