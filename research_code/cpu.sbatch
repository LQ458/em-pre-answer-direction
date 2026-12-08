#!/bin/bash
# CPU-only stages (scoring, installs) in the same container as the GPU stages, on the free preemptible CPU partition.
#   sbatch -A <slurm-account> -p general-preempt-cpu -t 01:00:00 --export=ALL,STAGES="install;score",SCRIPT=ability2_score.py cpu.sbatch
#SBATCH -J em-cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -o /path/to/scratch/em/testrun/logs/%x-%j.out
set -uo pipefail
export TR_ROOT=/path/to/scratch/em/testrun
SQSH=/path/to/scratch/lt/images/vllm_vllm-openai_v0.33.0.sqsh
export HF_HOME=/path/to/scratch/em/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=$TR_ROOT/pylib_score NLTK_DATA=$TR_ROOT/pylib_score/nltk_data
export NVIDIA_VISIBLE_DEVICES=void   # CPU node: skip the container's NVIDIA hook (no driver here)
echo "job $SLURM_JOB_ID on $(hostname) $(date) stages: $STAGES"
IFS=';' read -ra LIST <<< "$STAGES"
for s in "${LIST[@]}"; do
  echo "=== $s $(date +%T)"
  srun -c ${SLURM_CPUS_PER_TASK:-8} --container-image=$SQSH --container-env=NVIDIA_VISIBLE_DEVICES --container-mounts=/path/to/scratch:/path/to/scratch \
    bash -c "cd $HOME/em-testrun && python3 ${SCRIPT} $s" || { status=$?; echo "!!! stage failed: $s (exit $status)"; exit "$status"; }
done
echo "done $(date)"
