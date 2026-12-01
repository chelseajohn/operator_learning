#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=dc-gpu-devel
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
# Regression tests of NEOPIC (see README.md). On a login node, from the repository root:
#   SBATCH_ACCOUNT=<account> tests/regression/run.sh <data dir> <out dir> [case ...]
# On the login node it downloads the test data into <data dir> if it is not there
# (fetch_data.py; compute nodes have no internet) and submits itself to SLURM. In the job it
# runs all cases in tests/regression/cases (or the listed ones; "train" is the training check)
# with the code of the repository root, writes <out dir>/<case>/ and the environment record
# <out dir>/environment.txt, and compares with the baseline of the environment.
# Environment variables: ENVSCRIPT (default env/setup_jureca.sh),
# BASELINE (default <data dir>/baseline/$NEOPIC_ENV_TAG, the tag is set by ENVSCRIPT).
set -u
[ $# -ge 2 ] || { sed -n 7,8p "$0"; exit 2; }
CODE=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
T=$CODE/tests/regression
[ -f "$CODE/scripts/pic_eval/eval.py" ] || { echo "run from the repository root"; exit 2; }

if [ -z "${SLURM_JOB_ID:-}" ]; then
    # login node: get the data, then submit this script
    if [ ! -d "$1/checkpoints" ]; then
        ( source ${ENVSCRIPT:-$CODE/env/setup_jureca.sh} >/dev/null && python3 $T/fetch_data.py "$1" ) || exit 1
    fi
    mkdir -p "$2"
    exec sbatch -o "$2.log" "$0" "$@"
fi

REGDATA=$(cd "$1" && pwd); shift
OUT=$(mkdir -p "$1" && cd "$1" && pwd); shift
CASES=${@:-$(cd $T/cases && ls *.yaml | sed 's/.yaml//')}
GITINFO="$(git -C $CODE rev-parse HEAD) $(git -C $CODE status --short --untracked-files=no | wc -l) modified files"
source ${ENVSCRIPT:-$CODE/env/setup_jureca.sh}
BASELINE=${BASELINE:-$REGDATA/baseline/${NEOPIC_ENV_TAG:-unknown}}

{   echo "date: $(date -Is)"
    echo "code: $GITINFO"
    echo "environment: ${NEOPIC_ENV_TAG:-unknown} (${ENVSCRIPT:-env/setup_jureca.sh})"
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
        ( cd $D && srun python3 $CODE/scripts/train.py --config config.yaml > train.log 2>&1 )
    else
        ( cd $D && srun python3 $CODE/scripts/pic_eval/eval.py --config config.yaml > eval.log 2>&1 )
    fi
    echo "exit $? $(date +%T)"
done

if [ "$OUT" = "$(cd $BASELINE 2>/dev/null && pwd)" ]; then
    echo "new baseline written to $OUT"
elif [ -n "$(ls -A $BASELINE 2>/dev/null)" ]; then
    python3 $T/compare.py $OUT $BASELINE
else
    echo "no baseline at $BASELINE"; exit 1
fi
