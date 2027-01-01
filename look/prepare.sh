#!/bin/bash
#SBATCH --job-name=tessera-prep
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=tessera-prep-%j.log
# optional: make the practice blocks on ordinary processors, so that the GPU job (look/farmshare.sh) only has to train
set -e
W=/scratch/users/$USER/tessera; mkdir -p $W
export SIGN_FONT=$W/NotoSansEgyptianHieroglyphs-Regular.ttf
[ -f $W/env/ready ] || { uv venv --clear --python 3.12 $W/env; uv pip install --python $W/env/bin/python torch numpy scipy numba pillow opencv-python-headless; touch $W/env/ready; }
[ -f $W/views.pkl ] || $W/env/bin/python -m look.walls --work $W --jobs 16
echo ready to train
