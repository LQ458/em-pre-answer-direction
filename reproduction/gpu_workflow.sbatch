#!/bin/bash
# From the repository root: sbatch -A <account> -p <gpu-partition> --export=ALL,STAGES="train em;merge em" reproduction/gpu_workflow.sbatch
#SBATCH -J em-stages
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -o %x-%j.out
set -uo pipefail
: "${TR_ROOT:?set TR_ROOT to the run workspace}"
: "${CONTAINER_IMAGE:?set CONTAINER_IMAGE to the Slurm container image}"
SOURCE="$SLURM_SUBMIT_DIR/reproduction"
mkdir -p "$TR_ROOT/logs" || exit
export HF_HOME="${HF_HOME:-$TR_ROOT/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$TR_ROOT/vllm_cache}" PYTHONPATH="$TR_ROOT/pylib"
echo "job $SLURM_JOB_ID on $(hostname) $(date) stages: $STAGES"
# stop at once when the node reports no GPU; a GPU that nvidia-smi lists but CUDA cannot open
# fails the first stage instead, which now stops the job (see the loop below)
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "!!! no usable GPU on $(hostname)"; exit 1; }
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,nounits -l 30 >> "$TR_ROOT/logs/gpu_$SLURM_JOB_ID.csv" &
MON=$!
# one summary line per job, also for failed jobs (compute audit 2026-12-01): mean GPU busy share over the 30-s
# samples and GPU-hours
summary() {
  kill $MON 2>/dev/null
  awk -F', *' -v j=$SLURM_JOB_ID -v t0=$SECONDS 'NR > 1 && $2 ~ /^[0-9]+$/ {s += $2; n++} END {printf "GPU summary job %s: mean busy %.0f%% over %d samples, %.2f GPU-h\n", j, (n ? s / n : 0), n, t0 / 3600}' "$TR_ROOT/logs/gpu_$SLURM_JOB_ID.csv" | tee -a "$TR_ROOT/logs/gpu_summary.txt"
  echo "done $(date)"
}
trap summary EXIT
IFS=';' read -ra LIST <<< "$STAGES"
# a failed stage stops the job with its exit status, so later stages and afterok dependents do not run
for s in "${LIST[@]}"; do
  echo "=== $s $(date +%T)"
  read -ra args <<< "$s"
  srun -c "${SLURM_CPUS_PER_TASK:-16}" --container-image="$CONTAINER_IMAGE" --container-mounts="$TR_ROOT:$TR_ROOT,$SOURCE:$SOURCE" \
    python3 "$SOURCE/${SCRIPT:-pipeline.py}" "${args[@]}" || { status=$?; echo "!!! stage failed: $s (exit $status)"; exit "$status"; }
done
