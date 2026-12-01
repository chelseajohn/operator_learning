# Regression tests

GPU regression tests of the PIC evaluation (`scripts/pic_eval`) and of training: eight evaluation
cases in 1D, 2D and 3D and a short training run, compared with a stored baseline and with physics
bounds. Every PR that changes the code should pass them; tick the box in the PR template.

The tests run on any machine with one NVIDIA GPU. The baseline and the settings below were made and
tested on JURECA-DC (A100, Stages/2026); on other systems see [Other systems](#other-systems).

## Requirements

- One NVIDIA GPU (TF32 is switched off in the tests; an A100 runs all cases in about 5 minutes).
- The Python environment of the code (`requirements.txt`, PyTorch and CuPy for the CUDA version
  of the machine); on JURECA-DC: `env/setup_jureca.sh` (see `env/README.md`).
- Internet once, to download the test data (about 2 GB) from Hugging Face:
  [NEOPIC-framework/neopic-regression](https://huggingface.co/datasets/NEOPIC-framework/neopic-regression).

## Quick start (JURECA-DC)

Once: clone the repository and set up the environment (see `env/README.md`). Members of the
hai_1341 project can use the shared venv (the default of `env/setup_jureca.sh`); others create
their own on a login node and set `NEOPIC_VENV` to it in every shell:

```bash
bash env/create_venv.sh <venv path>
export NEOPIC_VENV=<venv path>
```

Then, for every PR (or whenever you want to check your code), on a login node from the repository
root:

```bash
SBATCH_ACCOUNT=<account> tests/regression/run.sh <data dir> <out dir>
```

and look at the end of `<out dir>.log`: `ALL PASSED`, or the list of failed checks. Put
`<data dir>` in the project space, not in `$HOME`; it is downloaded the first time and reused
afterwards.

## Run

```bash
tests/regression/run.sh [--local] <data dir> <out dir> [case ...]
```

From the repository root. If `<data dir>` does not hold the test data yet, `run.sh` first downloads
it (`fetch_data.py`, pinned revision). Then:

- with SLURM (`sbatch` available), it submits itself, since compute nodes often have no internet.
  The `#SBATCH` lines are the JURECA-DC defaults (partition `dc-gpu-devel`, one GPU); override
  them with the standard variables, e.g. `SBATCH_ACCOUNT`, `SBATCH_PARTITION`,
  `SBATCH_TIMELIMIT`. The log is `<out dir>.log`;
- with `--local` (or without SLURM), it runs on the current machine and prints to the terminal.

It runs all cases (or the listed ones, e.g. `wl2d_pif train`) with the code of the repository root,
writes `<out dir>/<case>/` and `<out dir>/environment.txt`, and compares with the baseline. To
compare again: `python tests/regression/compare.py <out dir> <baseline dir>`.

The software environment is set up by `ENVSCRIPT` (default `env/setup_jureca.sh`; `ENVSCRIPT=none`
uses the current environment). It sets `NEOPIC_ENV_TAG`, which selects the baseline
`<data dir>/baseline/$NEOPIC_ENV_TAG`; `BASELINE=<dir>` chooses another one.

## Cases

| case | test | particles | reference | NEOPIC checkpoint |
|---|---|---|---|---|
| `wl2d_pif` | 2D weak Landau, with particle output | 800k | PIF | `wl2d_2pi.pt` |
| `cyc2d_bh`, `cyc2d_bh_v0` | 2D cyclotron (`v0AtMinusHalf` false/true), with particle output | 1M | Barnes–Hut | `cyc2d_2pi.pt` |
| `wl3d_bh`, `wl3d_bh_save` | 3D weak Landau, without/with particle output | 164k | Barnes–Hut | `mini3d_2pi.pt` |
| `penning3d_pic`, `penning3d_pic_save` | 3D Penning trap, without/with particle output | 164k | PIC | `mini3d_2pi.pt` |
| `implicit1d_pif` | 1D weak Landau, implicit (Newton–GMRES), with particle output | 100k | PIF | `implicit1d_2pi.pt` |
| `train` | training check: 5 epochs, 2D weak Landau | 50k | – | – |

All evaluations run NEOPIC in FP32 (`tf32: false`). All checkpoints were trained with the code of
main (positions scaled by 2π); they are small models for testing, not the models of the paper.

## Checks (`compare.py`, bounds in `checks.yaml`)

1. **Baseline:** all diagnostics and particle output agree with the baseline: reference solvers
   within `tol.reference`, NEOPIC within `tol.neopic` (maximum relative difference per quantity).
2. **Physics:** energy drift of NEOPIC and of the reference, and the deviation of the NEOPIC field
   energy from the reference, below the bounds of each case. These do not depend on the baseline.
3. **Training:** final validation error below the bound and decreasing training loss. The loss
   curve is not compared with the baseline (GPU training need not be bitwise reproducible).

## If a check fails

1. Look at the failed case: `<out dir>/<case>/eval.log` (or `train.log` for `train`) for errors,
   and the values printed by `compare.py` (which quantity, how large the difference is).
2. Compare `<out dir>/environment.txt` with the one of the baseline: a changed module, package,
   driver or GPU can explain small differences.
3. If the code change was not meant to change the results, fix the code. If it was (new numerics,
   new checkpoints), explain the differences in the PR and update the baseline in a PR of its own.

## Other systems

The checks of the baseline use tight tolerances (NEOPIC 1e-5), which other GPUs or library
versions need not meet; the physics and training checks remain meaningful. On another system:

1. set up the environment (`requirements.txt`, PyTorch and CuPy for your CUDA) and use it with
   `ENVSCRIPT=none` (or write a setup script like `env/setup_jureca.sh` that sets
   `NEOPIC_ENV_TAG`);
2. run against the JURECA baseline, `BASELINE=<data dir>/baseline/stages2026`, and check that the
   physics checks pass and the baseline differences are small;
3. for regular use, write a baseline of your environment once
   (`tests/regression/run.sh --local <data dir> <data dir>/baseline/<your tag>`) and compare
   with it afterwards.

## Test data (`<data dir>`)

| path | content |
|---|---|
| `checkpoints/` | fixed NEOPIC checkpoints; `training_runs/` holds their training configs and logs |
| `data/stats_*.h5` | normalization statistics (`infos/` of the training datasets) |
| `data/bh_*.h5` | first 8 steps of the Barnes–Hut reference runs |
| `training/` | dataset of the training check |
| `baseline/<environment>/` | baseline outputs and `environment.txt` for each software environment |

`make_data.py` (kept for reference) created the data files from the full datasets; the dataset card
describes them.

## Updating the baseline

Only in a PR of its own, when the results change on purpose (new checkpoints, a deliberate change
of the numerics) or for a new environment (e.g. a new Stages on JURECA):

1. run the tests and check that the physics checks pass and the differences are explained;
2. write the new baseline: `run.sh <data dir> <data dir>/baseline/<environment>` (the comparison is
   skipped);
3. upload it as a new revision of the Hugging Face dataset and pin that revision in
   `fetch_data.py`. Upload only the data, not the run logs and configs (they contain local paths):
   `hf upload NEOPIC-framework/neopic-regression <data dir> . --repo-type dataset --exclude "baseline/**/config.yaml" "baseline/**/eval.log" "baseline/**/*.md" "baseline/**/*.png" "baseline/**/*.pt"`;
4. say in the PR why the baseline changed.
