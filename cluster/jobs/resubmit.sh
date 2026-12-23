#!/bin/bash
#
# Sourced by the jobs of a training, with SCRIPT set to their own path. Submits the job that resumes this training if
# this one ends without success (time limit, crash, lost node). It is dropped by Slurm if this one completes.

export RUN_ID=${RUN_ID:-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}}
RESTARTS=${RESTARTS:-0}

# The next job asks for the resources of this one, the options given to sbatch not being kept otherwise
CONSTRAINT=$(squeue -h -j $SLURM_JOB_ID -o %f)
RESOURCES=(
    --job-name=$SLURM_JOB_NAME
    --account=$SLURM_JOB_ACCOUNT
    --nodes=$SLURM_JOB_NUM_NODES
    --ntasks-per-node=$SLURM_NTASKS_PER_NODE
    --gres=${SLURM_GPUS_ON_NODE:+gpu:}${SLURM_GPUS_ON_NODE:-none}
    --constraint="${CONSTRAINT/(null)/}"
    --cpus-per-task=$SLURM_CPUS_PER_TASK
    --mem=${SLURM_MEM_PER_NODE}M
    --time=$(squeue -h -j $SLURM_JOB_ID -o %l)
)

if ((RESTARTS < ${MAX_RESTARTS:-12})); then
    sbatch --dependency=afternotok:$SLURM_JOB_ID --kill-on-invalid-dep=yes \
        --export=ALL,RUN_ID=$RUN_ID,RESTARTS=$((RESTARTS + 1)) \
        "${RESOURCES[@]}" "$SCRIPT" "$@"
fi
