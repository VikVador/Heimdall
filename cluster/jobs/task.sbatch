#!/bin/bash
#
#   ~~  ~~~  ~~~   ~~  ~~~~  ~~   ~~~  ~~~   ~~  ~~~  ~~  ~~  ~~~  ~~~   ~~
#        ~~~      .-'''-.      ~~~       .-'''-.      ~~~       .-'''-.
#   _.-'''-._.-'''       '''-._.-'''-._.'       '''-._.-'''-._.'       '''-.
#
#
#                       H   E   I   M   D   A   L   L
#
#
#   ~~  ~~~  ~~~   ~~  ~~~~  ~~   ~~~  ~~~   ~~  ~~~  ~~  ~~  ~~~  ~~~   ~~
#
#SBATCH --job-name=heimdall-task
#SBATCH --account=torch_pr_347_general
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=cluster/logs/%x-%j.out

# A script on one node, on CPUs (default) or on one GPU, alone or as a job array whose index replaces {task}:
#
#     sbatch [options] cluster/jobs/task.sbatch <folder of experiments/> <command>
#
# e.g. the fake observations, 64 CPU tasks at once:
#
#     sbatch --array=0-63 cluster/jobs/task.sbatch data python -u fake_observations.py --style l4 --task {task} --tasks 64
#
# and on a GPU, with the options of sbatch (the account of Courant reaching its L40S, RTX Pro 6000 and H200):
#
#     sbatch --account=torch_pr_347_courant --gres=gpu:1 --constraint=l40s --array=0-9 \
#         cluster/jobs/task.sbatch autoencoders python -u diagnose.py --run <run> --task {task} --tasks 10
FOLDER=$1
shift
COMMAND="${*//\{task\}/${SLURM_ARRAY_TASK_ID:-0}}"

# Environment overlay and container image
OVERLAY=$SCRATCH/env/heimdall.ext3
IMAGE=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=$PWD

cd experiments/$FOLDER

apptainer exec --nv --overlay $OVERLAY:ro $IMAGE bash -c "
    source /ext3/env.sh
    $COMMAND
"
