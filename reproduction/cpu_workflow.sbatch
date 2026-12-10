#!/bin/bash
# CPU-only stages (scoring, installs) in the same container as the GPU stages, on the free preemptible CPU partition.
# From the repository root: sbatch -A <account> -p <cpu-partition> --export=ALL,STAGES="score" reproduction/cpu_workflow.sbatch
#SBATCH -J em-cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -o %x-%j.out
set -uo pipefail
: "${TR_ROOT:?set TR_ROOT to the run workspace}"
: "${CONTAINER_IMAGE:?set CONTAINER_IMAGE to the Slurm container image}"
SOURCE="$SLURM_SUBMIT_DIR/reproduction"
export HF_HOME="${HF_HOME:-$TR_ROOT/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$TR_ROOT/pylib_score" NLTK_DATA="$TR_ROOT/pylib_score/nltk_data"
export NVIDIA_VISIBLE_DEVICES=void   # CPU node: skip the container's NVIDIA hook (no driver here)
echo "job $SLURM_JOB_ID on $(hostname) $(date) stages: $STAGES"
IFS=';' read -ra LIST <<< "$STAGES"
for s in "${LIST[@]}"; do
  echo "=== $s $(date +%T)"
  read -ra args <<< "$s"
  srun -c "${SLURM_CPUS_PER_TASK:-8}" --container-image="$CONTAINER_IMAGE" --container-env=NVIDIA_VISIBLE_DEVICES --container-mounts="$TR_ROOT:$TR_ROOT,$SOURCE:$SOURCE" \
    python3 "$SOURCE/${SCRIPT:-report_capabilities.py}" "${args[@]}" || { status=$?; echo "!!! stage failed: $s (exit $status)"; exit "$status"; }
done
echo "done $(date)"
