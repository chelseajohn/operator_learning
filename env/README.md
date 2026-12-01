# Environment

`setup_jureca.sh` sets up NEOPIC on JURECA-DC: the modules of Stages/2026 (Python 3.13,
PyTorch 2.9.1, CuPy 13.6 for CUDA 13, SciPy-Stack 2025b, mpi4py, h5py) and a venv with the
packages of `requirements_jureca.txt`.

```bash
bash env/create_venv.sh [<venv path>]   # once, on a login node
source env/setup_jureca.sh              # in every shell or job script
```

The shared venv of the hai_1341 project is `/p/project1/hai_1341/neopic_envs/stages2026`
(default); use another one with `NEOPIC_VENV=<path>`.

Notes:
- The pip `cufinufft` wheel is built for CUDA 12; `setup_jureca.sh` puts the CUDA 12 runtime and
  cuFFT shipped with the PyTorch module on `LD_LIBRARY_PATH`.
- `opt-einsum` is not a module in Stages/2026 and is installed in the venv.
- When the stage changes (e.g. Stages/2027): update the module versions here and
  `NEOPIC_ENV_TAG`, create a new venv, run the regression tests (`tests/regression`) and add a
  baseline for the new environment.
