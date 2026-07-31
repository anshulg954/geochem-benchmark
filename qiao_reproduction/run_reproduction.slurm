#!/bin/bash
#SBATCH --job-name=qiao_repro
#SBATCH --output=../logs/qiao_repro_output_%j.log
#SBATCH --error=../logs/qiao_repro_error_%j.log
#SBATCH --time=08:00:00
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

cd /work/dlclarge1/guptaa-geochem/geochem-benchmark/qiao_reproduction

echo "CUDA available:"
python -c 'import torch; print(torch.cuda.is_available())'

# Resumes from results/checkpoint_{NoLiquid,Liquid}.pkl -- rows already
# checkpointed by the earlier CPU run (ert/catboost/stacking, rows 1-11 of
# NoLiquid) are skipped automatically; this run fills in the rest (remaining
# ert/catboost/stacking rows + all tabpfn2.5/tabpfn3.0/tabicl rows) on GPU.
python -u run_reproduction.py

echo "End Time: $(date)"
echo "Job completed."
