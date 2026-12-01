# Environment

The code needs Python with PyTorch and CuPy for the CUDA version of the machine, plus the packages
of `requirements.txt` (repository root).

On other machines, install these packages in any way (venv, conda, container), activate the
environment, and run the regression tests with `ENVSCRIPT=none`, so that `run.sh` uses the active
environment instead of loading the JURECA setup (see `tests/regression/README.md`):

```bash
conda activate <env>        # or: source <venv>/bin/activate
ENVSCRIPT=none tests/regression/run.sh --local <data dir> <out dir>
```

## JURECA-DC (tested setup)

`setup_jureca.sh` loads the modules of Stages/2026 (Python 3.13, PyTorch 2.9.1, CuPy 13.6 for
CUDA 13, SciPy-Stack 2025b, mpi4py, h5py) and a venv with the packages of
`requirements_jureca.txt`:

```bash
bash env/create_venv.sh [<venv path>]   # once, on a login node (needs internet)
source env/setup_jureca.sh              # in every shell or job script
```

The shared venv of the hai_1341 project is the default; use another one with
`NEOPIC_VENV=<path>`.

Notes:
- The pip `cufinufft` wheel is built for CUDA 12; `setup_jureca.sh` puts the CUDA 12 runtime and
  cuFFT shipped with the PyTorch module on `LD_LIBRARY_PATH`.
- `opt-einsum` is not a module in Stages/2026 and is installed in the venv.
- `NEOPIC_ENV_TAG` (here `stages2026`) selects the baseline of the regression tests.
- When the stage changes (e.g. Stages/2027): update the module versions and `NEOPIC_ENV_TAG`,
  create a new venv, run the regression tests against the old baseline and add a baseline for the
  new environment (`tests/regression/README.md`).
