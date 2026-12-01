#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=dc-gpu-devel
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
# Regression tests of NEOPIC (see README.md). From the repository root:
#   sbatch -A <account> -o <out>.log tests/regression/run.sh <out dir> [case ...]
# Runs all cases in tests/regression/cases (or the listed ones; "train" is the training
# check) with the code of the repository root, writes <out dir>/<case>/ and the
# environment record <out dir>/environment.txt, then compares with the baseline.
# Environment variables: REGDATA (shared data, default below), BASELINE (default
# $REGDATA/baseline), ENVSCRIPT (default tests/regression/setup_jureca.sh).
set -u
CODE=$(cd "${SLURM_SUBMIT_DIR:-.}" && pwd)
T=$CODE/tests/regression
[ -f "$CODE/scripts/pic_eval/eval.py" ] || { echo "submit from the repository root"; exit 2; }
OUT=$(mkdir -p "$1" && cd "$1" && pwd); shift
REGDATA=${REGDATA:-/p/project1/hai_1341/neopic_regression}
BASELINE=${BASELINE:-$REGDATA/baseline}
CASES=${@:-$(cd $T/cases && ls *.yaml | sed 's/.yaml//')}
GITINFO="$(git -C $CODE rev-parse HEAD) $(git -C $CODE status --short --untracked-files=no | wc -l) modified files"
source ${ENVSCRIPT:-$T/setup_jureca.sh}

{   echo "date: $(date -Is)"; echo "host: $(hostname)"
    echo "code: $GITINFO"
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

if [ "$OUT" != "$(cd $BASELINE 2>/dev/null && pwd)" ] && [ -n "$(ls -A $BASELINE 2>/dev/null)" ]; then
    python3 $T/compare.py $OUT $BASELINE
fi
