#!/bin/bash
# Create the NEOPIC venv on a JURECA login node (needs internet):
# bash env/create_venv.sh [<venv path>]     (default: $NEOPIC_VENV or the shared path in setup_jureca.sh)
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export NEOPIC_VENV=${1:-${NEOPIC_VENV:-/p/project1/hai_1341/neopic_envs/stages2026}}
source $HERE/setup_jureca.sh >/dev/null 2>&1 || true  # load system modules 

# Create python venv and activate venv 
# to pip install only essential requirements
# use requirements.txt in root dir for the full list 
python3 -m venv --system-site-packages $NEOPIC_VENV
source $NEOPIC_VENV/bin/activate
pip install --upgrade pip
pip install -r $HERE/requirements_jureca.txt

# Verfiy installation
source $HERE/setup_jureca.sh
python3 -c "
import torch, cupy, cufinufft, finufft, opt_einsum, configmypy
print(
    'NEOPIC venv ok: torch', torch.__version__,
    'cupy', cupy.__version__
)
"
