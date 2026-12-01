# Regression tests

GPU regression tests of the PIC evaluation (`scripts/pic_eval`) and of training, run on
JURECA-DC. Every PR that changes the code should pass them; tick the box in the PR template.

## Run

From the repository root, on a JURECA login node:

```bash
sbatch -A <account> -o regression.log tests/regression/run.sh <out dir>
```

This runs all cases (about 5 min on one A100, plus queueing) with the code of the repository root, writes
`<out dir>/<case>/` and `<out dir>/environment.txt`, and compares with the baseline. The end
of `regression.log` shows `ALL PASSED` or the failed checks. To run selected cases:
`run.sh <out dir> wl2d_pif train`. To compare again: `python tests/regression/compare.py <out dir> $REGDATA/baseline`.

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

## Shared data (`REGDATA`, default `/p/project1/hai_1341/neopic_regression`)

| path | content |
|---|---|
| `checkpoints/` | fixed NEOPIC checkpoints; `train_*/` holds the configs and logs of `wl2d_2pi.pt`, `cyc2d_2pi.pt` |
| `data/stats_*.h5` | normalization statistics (`infos/` of the training datasets) |
| `data/bh_*.h5` | first 8 steps of the PEPC references |
| `training/` | dataset of the training check |
| `baseline/` | baseline outputs and `environment.txt` |

`make_data.py` with `data_sources.yaml` documents where these files come from. `wl2d_2pi.pt` and
`cyc2d_2pi.pt` were trained with the code of main (2π position scaling); the 3D and 1D checkpoints
are the paper models (6.28 scaling, 5e-4 relative difference to 2π; the mode permute only
affected 2D).

## Environment

`setup_jureca.sh` loads the modules (Stages/2025) and activates the NEOPIC venv (`NEOPIC_VENV`;
another environment script can be given with `ENVSCRIPT`). `environment.txt` records the code
commit, GPU, driver, torch/CUDA/cuDNN/CuPy versions, modules and `pip freeze`, so a failure can
be traced to a code or an environment change.

## Updating the baseline

Only in a PR of its own, when the results change on purpose (new checkpoints, a deliberate
change of the numerics) or the environment changes (modules, venv):

1. run the tests and check that the physics checks pass and the differences are explained;
2. move the run to the baseline: `mv <out dir> $REGDATA/baseline` (keep the old one as
   `baseline_<date>`);
3. say in the PR why the baseline changed.
