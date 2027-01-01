#!/bin/bash
# line up everything so nobody has to watch:  bash look/autopilot.sh [PREPARE_JOB GPU_JOB]
# - preparation gets a second try if the first one fails
# - three spare GPU jobs carry on from the last save if training is cut off; they stop at once if it is already done
set -e
cd "$(dirname "$0")/.."
M="--mail-type=END,FAIL"
P=$1; G=$2
[ -n "$P" ] || P=$(sbatch --parsable look/prepare.sh)
P2=$(sbatch --parsable $M --dependency=afterany:$P look/prepare.sh)
if [ -n "$G" ]; then
  scontrol update JobId=$G Dependency=afterok:$P2 || echo "job $G has already started or ended: leaving it alone"
else
  G=$(sbatch --parsable $M --time=06:00:00 --dependency=afterok:$P2 look/farmshare.sh)
fi
N=$G
for i in 1 2 3; do N=$(sbatch --parsable $M --time=06:00:00 --dependency=afterany:$N look/farmshare.sh); echo "spare GPU job $i: $N"; done
echo "all set: preparation $P, second try $P2, GPU job $G"
squeue -u "$USER"
