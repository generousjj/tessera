#!/bin/bash
#SBATCH --job-name=tessera
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=tessera-%j.log
# run from the repository folder:  sbatch look/farmshare.sh
# if it stops early, submit it again: it carries on from the last save
set -e
export OMP_NUM_THREADS=2 SIGN_FONT=/scratch/users/$USER/tessera/NotoSansEgyptianHieroglyphs-Regular.ttf
W=/scratch/users/$USER/tessera; mkdir -p $W
nvidia-smi
[ -f $W/env/ready ] || { uv venv --clear --python 3.12 $W/env; uv pip install --python $W/env/bin/python torch numpy scipy numba pillow opencv-python-headless; touch $W/env/ready; }
[ -f $W/views.pkl ] || $W/env/bin/python -m look.walls --work $W --jobs 16
$W/env/bin/python -m look.train --work $W --out $W/look.pt --jobs 14
cp $W/look.pt ~/look.pt
echo finished: look.pt is in your home folder
