#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=dc-gpu-devel
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00


# Regression tests of NEOPIC (see README.md).
# From the repository root:
#   tests/regression/run.sh [--local] <data dir> <out dir> [case ...]
#
# Downloads the test data into <data dir> if it is not there (uses fetch_data.py; needs internet),
# then runs all cases in tests/regression/cases (or the listed ones; "train" is the training
# check), writes <out dir>/<case>/ and the environment
# record <out dir>/environment.txt, and compares with the baseline.
# With SLURM (sbatch available, w/o --local flag) the script submits job after the data
# download with the JURECA-DC defaults at the top of the file; override them with SBATCH_ACCOUNT,
# SBATCH_PARTITION, SBATCH_TIMELIMIT, ...); with --local it runs on the current machine.
# Environment variables:
#   ENVSCRIPT  script that sets up the software environment (default env/setup_jureca.sh;
#              "none" uses the $NEOPIC_VENV user environment)
#   BASELINE   baseline to compare with (default <data dir>/baseline/$NEOPIC_ENV_TAG, the tag
#              is set by ENVSCRIPT or exported by user)

set -u
LOCAL=0; [ "${1:-}" = --local ] && { LOCAL=1; shift; }
[ $# -ge 2 ] || { sed -n 10,11p "$0"; exit 2; }
mkdir -p "$1" "$2" || { echo "cannot create $1 or $2" >&2; exit 2; }
CODE=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
T=$CODE/tests/regression
[ -f "$CODE/scripts/pic_eval/eval.py" ] || { echo "run from the repository root"; exit 2; }
ENVSCRIPT=${ENVSCRIPT:-$CODE/env/setup_jureca.sh}
setup_env() {
    # To use JURECA-DC environment
    if [ "$ENVSCRIPT" != "none" ]; then
        source "$ENVSCRIPT"
        return $?
    fi

    # Skip if a Python virtual environment is already active
    if [ -n "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]; then
        echo "Using active environment: ${VIRTUAL_ENV:-${CONDA_PREFIX:-}}"
        return 0
    fi

    # Check whether user NEOPIC environment exists
    if [ ! -f "${NEOPIC_VENV:-}/bin/activate" ]; then
        echo "ERROR: no active environment and NEOPIC_VENV not set or not found (${NEOPIC_VENV:-unset})" >&2
        return 1
    fi

    # Activate user NEOPIC environment
    source "$NEOPIC_VENV/bin/activate"
    echo "NEOPIC user environment activated at $NEOPIC_VENV" >&2
    
}

if [ -z "${SLURM_JOB_ID:-}" ]; then
    # before the run (login node or local machine): record the code state (git may be missing on
    # compute nodes) and get the data
    export NEOPIC_GITINFO="$(git -C $CODE rev-parse HEAD 2>/dev/null) $(git -C $CODE status --short --untracked-files=no 2>/dev/null | wc -l) modified files"
    if [ ! -d "$1/checkpoints" ]; then
        ( setup_env >/dev/null && python3 $T/fetch_data.py "$1" ) || exit 1
    fi
    if [ $LOCAL = 0 ] && command -v sbatch >/dev/null; then
        exec sbatch -o "$2.log" "$0" "$@"
    fi
    LAUNCH=""
else
    LAUNCH="srun"
fi

REGDATA=$(cd "$1" && pwd); shift
OUT=$(cd "$1" && pwd); shift
CASES=${@:-$(cd $T/cases && ls *.yaml | sed 's/.yaml//')}
GITINFO=${NEOPIC_GITINFO:-unknown}
setup_env
BASELINE=${BASELINE:-$REGDATA/baseline/${NEOPIC_ENV_TAG:-stages2026}}

{   echo "date: $(date -Is)"
    echo "code: $GITINFO"
    echo "environment: ${NEOPIC_ENV_TAG:-stages2026} (${ENVSCRIPT#$CODE/})"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort -u
    python3 -c "import torch, cupy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), 'cupy', cupy.__version__)"
    echo "--- modules"; module -t list 2>&1
    echo "--- pip freeze"; pip freeze 2>/dev/null
} > $OUT/environment.txt

for c in $CASES; do
    D=$OUT/$c; rm -rf $D; mkdir -p $D
    sed -e "s#REGDATA#$REGDATA#g" -e "s#EVALDIR#$D#g" $T/cases/$c.yaml > $D/config.yaml
    echo "=== $c $(date +%T)"
    if [ "$c" = train ]; then
        ( cd $D && $LAUNCH python3 $CODE/scripts/train.py --config config.yaml > train.log 2>&1 )
    else
        ( cd $D && $LAUNCH python3 $CODE/scripts/pic_eval/eval.py --config config.yaml > eval.log 2>&1 )
    fi
    echo "exit $? $(date +%T)"
done

if [ "$OUT" = "$(cd $BASELINE 2>/dev/null && pwd)" ]; then
    echo "new baseline written to $OUT"
elif [ -n "$(ls -A $BASELINE 2>/dev/null)" ]; then
    python3 $T/compare.py $OUT $BASELINE
else
    echo "no baseline at $BASELINE (set BASELINE, see README.md)"; exit 1
fi
