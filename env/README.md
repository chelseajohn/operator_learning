# Environment

The code requires the environment mentioned in [Base Environment](../README.md#-base-environment). Create a python environment and install the dependencies as shown in [Code Setup](../README.md#-code-setup-instructions).

## JURECA-DC (tested setup)

[setup_jureca.sh](setup_jureca.sh) loads the modules of `Stages/2026` (`Python 3.13, PyTorch 2.9.1, CuPy 13.6 for
CUDA 13, SciPy-Stack 2025b, mpi4py, h5py`) and a venv with the packages of [requirements_jureca.txt](requirements_jureca.txt):

```bash
bash env/create_venv.sh <venv path>     # NEOPIC_VENV=<venv path>
source env/setup_jureca.sh              # in every shell or job script
```

The shared venv of the `hai_1341 project` is the default `NEOPIC_VENV`, export `NEOPIC_VENV=<venv_path>` to use user JUREAC-DC environment.

### Notes:
- The pip `cufinufft` wheel is built for CUDA 12; `setup_jureca.sh` puts the CUDA 12 runtime and
  cuFFT shipped with the PyTorch module on `LD_LIBRARY_PATH`.
- `opt-einsum` is not a module in Stages/2026 and is installed in the venv.
- `NEOPIC_ENV_TAG` (here `stages2026`) selects the baseline of the regression tests.
- When the stage changes (e.g. Stages/2027): update the module versions and `NEOPIC_ENV_TAG`,
  create a new venv, run the regression tests against the old baseline and add a baseline for the
  new environment.
