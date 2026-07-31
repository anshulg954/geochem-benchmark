#!/bin/bash
#SBATCH --job-name=eval_compositional
#SBATCH --output=../logs/compositional_output_%j.log
#SBATCH --error=../logs/compositional_error_%j.log
#SBATCH --time=23:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=mldlc2_gpu-l40s
#SBATCH --gres=gpu:1

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"

export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8

source /work/dlclarge1/guptaa-geochem/venv_py312/bin/activate

cd /work/dlclarge1/guptaa-geochem/geochem-benchmark/compositional_track

echo "CUDA available:"
python -c 'import torch; print(torch.cuda.is_available())'

# Resumes automatically from results/benchmark_outputs_compositional/
# raw_combined_results.csv -- already-checkpointed (dataset, feature_transform,
# data_module, model) combinations are skipped, never recomputed. Safe to
# resubmit at any time (never run two instances concurrently -- single
# sequential process, no locking on the checkpoint file).
python -u benchmark_compositional.py

echo "End Time: $(date)"
echo "Job completed."
