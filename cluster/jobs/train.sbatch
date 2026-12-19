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
#SBATCH --job-name=heimdall-train
#SBATCH --account=torch_pr_347_courant
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --constraint=rtx6000
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH --output=cluster/logs/%x-%j.out

# Training of a model on every GPU of the job, one process per GPU, on one or several nodes:
#
#     sbatch [options] cluster/jobs/train.sbatch <folder of experiments/> <configuration> [index in its grid]
#
# The options of sbatch replace the resources above (--gres and --mem being per node), e.g. 16 H200 on two nodes:
#
#     sbatch --nodes=2 --ntasks-per-node=8 --gres=gpu:8 --constraint=h200 --mem=1000G \
#         cluster/jobs/train.sbatch processor-meanflow fake-l4.yml
FOLDER=$1
CONFIG=$2
INDEX=${3:-0}

# Environment overlay and container image
OVERLAY=$SCRATCH/env/heimdall.ext3
IMAGE=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((10000 + 10#$(echo -n $SLURM_JOBID | tail -c 4)))
export WORLD_SIZE=$SLURM_NTASKS
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=$PWD

# Direct transfers between GPUs hang on some nodes
export NCCL_P2P_DISABLE=1

# The job that resumes this training if it stops before its end (time limit, crash, lost node)
SCRIPT=cluster/jobs/train.sbatch
source cluster/jobs/resubmit.sh

cd experiments/$FOLDER

srun --kill-on-bad-exit=1 apptainer exec --nv --overlay $OVERLAY:ro $IMAGE bash -c "
    source /ext3/env.sh
    RANK=\$SLURM_PROCID LOCAL_RANK=\$SLURM_LOCALID python -u train.py --run-id $RUN_ID --config $CONFIG --index $INDEX
"
