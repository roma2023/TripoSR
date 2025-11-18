#!/bin/bash
#SBATCH --job-name=chair_gpu
#SBATCH --output=chair_gpu_%j.out
#SBATCH --error=chair_gpu_%j.err
#SBATCH --partition=gpu2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --mcs-label=user

# Print job info
echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "GPU info:"
nvidia-smi

# Activate conda environment
source /data1/rsaparkh/miniconda3/bin/activate
conda activate tripo

# Change to working directory (adjust this to your actual directory)
cd ~/tripo/TripoSR

# Run your command
python run.py examples/chair.png --output-dir output/

# Deactivate conda
conda deactivate

echo "Job finished at: $(date)"
