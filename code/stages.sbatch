#!/bin/bash
#   sbatch -A <slurm-account> -p general-gpu -t 03:00:00 --export=ALL,STAGES="train em;merge em" stages.sbatch
#SBATCH -J em-stages
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -o /path/to/scratch/em/testrun/logs/%x-%j.out
set -uo pipefail
export TR_ROOT=/path/to/scratch/em/testrun
SQSH=/path/to/scratch/lt/images/vllm_vllm-openai_v0.33.0.sqsh
export HF_HOME=/path/to/scratch/em/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=/path/to/scratch/lt/vllm_cache PYTHONPATH=$TR_ROOT/pylib
echo "job $SLURM_JOB_ID on $(hostname) $(date) stages: $STAGES"
# stop at once when the node reports no GPU; a GPU that nvidia-smi lists but CUDA cannot open (c2-gpu-026,
# 2026-12-01) fails the first stage instead, which now stops the job (see the loop below)
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "!!! no usable GPU on $(hostname)"; exit 1; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,nounits -l 30 >> $TR_ROOT/logs/gpu_$SLURM_JOB_ID.csv &
MON=$!
# one summary line per job, also for failed jobs (compute audit 2026-12-01): mean GPU busy share over the 30-s
# samples and GPU-hours
summary() {
  kill $MON 2>/dev/null
  awk -F', *' -v j=$SLURM_JOB_ID -v t0=$SECONDS 'NR > 1 && $2 ~ /^[0-9]+$/ {s += $2; n++} END {printf "GPU summary job %s: mean busy %.0f%% over %d samples, %.2f GPU-h\n", j, (n ? s / n : 0), n, t0 / 3600}' $TR_ROOT/logs/gpu_$SLURM_JOB_ID.csv | tee -a $TR_ROOT/logs/gpu_summary.txt
  echo "done $(date)"
}
trap summary EXIT
IFS=';' read -ra LIST <<< "$STAGES"
# a failed stage stops the job with its exit status, so later stages and afterok dependents do not run
for s in "${LIST[@]}"; do
  echo "=== $s $(date +%T)"
  srun -c ${SLURM_CPUS_PER_TASK:-16} --container-image=$SQSH --container-mounts=/path/to/scratch:/path/to/scratch \
    bash -c "cd $HOME/em-testrun && python3 ${SCRIPT:-pipeline.py} $s" || { status=$?; echo "!!! stage failed: $s (exit $status)"; exit "$status"; }
done
