# NEOPIC environment on JURECA-DC: modules of Stages/2026 + the NEOPIC venv
# (create it once with env/create_venv.sh). 
# Usage: source env/setup_jureca.sh
# Override the venv with NEOPIC_VENV=<path>.
module purge
module load Stages/2026
module load GCC/14.3.0
module load Python/3.13.5 \
            OpenMPI/5.0.8 \
            CUDA/13 \
            NCCL/default-CUDA-13 \
            FFTW/3.3.10 \
            FFTW.MPI/3.3.10 \
            PyTorch/2.9.1 \
            SciPy-Stack/2025b \
            mpi4py/4.1.0 \
            h5py/3.14.0 \
            imageio/2.37.0 \
            CuPy/13.6.0-CUDA-13 \
            Pillow/11.3.0  \
            tqdm/4.67.1 \
            PyYAML/6.0.2 \

# Profiling
# module load Nsight-Systems/2025.5.1
# module load Nsight-Compute/2025.3.1

export NEOPIC_ENV_TAG=stages2026   # selects the regression baseline (tests/regression)
NEOPIC_VENV=${NEOPIC_VENV:-/p/project1/hai_1341/neopic_envs/stages2026}

if [ -f "$NEOPIC_VENV/bin/activate" ]; then
    source $NEOPIC_VENV/bin/activate
    echo "NEOPIC environment activated at $NEOPIC_VENV" >&2
    # The pip cufinufft wheel is built for CUDA 12 (libcudart.so.12, libcufft.so.11); 
    # Stages/2026 provides CUDA 13, so use the CUDA 12 libraries shipped with the PyTorch module.
    _NV=$(python3 -c "import nvidia, os; print(list(nvidia.__path__)[0])")
    export LD_LIBRARY_PATH=$_NV/cuda_runtime/lib:$_NV/cufft/lib:${LD_LIBRARY_PATH:-}
    unset _NV
    export PYTHONPATH=$NEOPIC_VENV/lib/python*/site-packages:$PYTHONPATH
else
    echo "setup_jureca.sh: no venv at $NEOPIC_VENV (create it with env/create_venv.sh)"
fi
