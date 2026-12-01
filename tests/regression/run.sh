#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=dc-gpu-devel
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
# Regression tests of NEOPIC (see README.md). From the repository root:
#   tests/regression/run.sh [--local] <data dir> <out dir> [case ...]
# Downloads the test data into <data dir> if it is not there (fetch_data.py; needs internet),
# then runs all cases in tests/regression/cases (or the listed ones; "train" is the training
# check) with the code of the repository root, writes <out dir>/<case>/ and the environment
# record <out dir>/environment.txt, and compares with the baseline.
# With SLURM (sbatch available, no --local) the script submits itself after the download (the
# #SBATCH lines above are the JURECA-DC defaults; override them with SBATCH_ACCOUNT,
# SBATCH_PARTITION, SBATCH_TIMELIMIT, ...); with --local it runs on the current machine.
# Environment variables:
#   ENVSCRIPT  script that sets up the software environment (default env/setup_jureca.sh;
#              "none" uses the current environment)
#   BASELINE   baseline to compare with (default <data dir>/baseline/$NEOPIC_ENV_TAG, the tag
#              is set by ENVSCRIPT)
set -u
LOCAL=0; [ "${1:-}" = --local ] && { LOCAL=1; shift; }
[ $# -ge 2 ] || { sed -n 7,8p "$0"; exit 2; }
CODE=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
T=$CODE/tests/regression
[ -f "$CODE/scripts/pic_eval/eval.py" ] || { echo "run from the repository root"; exit 2; }
ENVSCRIPT=${ENVSCRIPT:-$CODE/env/setup_jureca.sh}
setup_env() { [ "$ENVSCRIPT" = none ] || source "$ENVSCRIPT"; }

if [ -z "${SLURM_JOB_ID:-}" ]; then
    # before the run (login node or local machine): record the code state (git may be missing on
    # compute nodes) and get the data
    export NEOPIC_GITINFO="$(git -C $CODE rev-parse HEAD 2>/dev/null) $(git -C $CODE status --short --untracked-files=no 2>/dev/null | wc -l) modified files"
    if [ ! -d "$1/checkpoints" ]; then
        ( setup_env >/dev/null && python3 $T/fetch_data.py "$1" ) || exit 1
    fi
    if [ $LOCAL = 0 ] && command -v sbatch >/dev/null; then
        mkdir -p "$2"
        exec sbatch -o "$2.log" "$0" "$@"
    fi
    LAUNCH=""
else
    LAUNCH="srun"
fi

REGDATA=$(cd "$1" && pwd); shift
OUT=$(mkdir -p "$1" && cd "$1" && pwd); shift
CASES=${@:-$(cd $T/cases && ls *.yaml | sed 's/.yaml//')}
GITINFO=${NEOPIC_GITINFO:-unknown}
setup_env
BASELINE=${BASELINE:-$REGDATA/baseline/${NEOPIC_ENV_TAG:-unknown}}

{   echo "date: $(date -Is)"
    echo "code: $GITINFO"
    echo "environment: ${NEOPIC_ENV_TAG:-unknown} (${ENVSCRIPT#$CODE/})"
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
