```
  ~~  ~~~  ~~~   ~~  ~~~~  ~~   ~~~  ~~~   ~~  ~~~  ~~  ~~  ~~~  ~~~   ~~
       ~~~      .-'''-.      ~~~       .-'''-.      ~~~       .-'''-.
  _.-'''-._.-'''       '''-._.-'''-._.'       '''-._.-'''-._.'       '''-.


                      H   E   I   M   D   A   L   L


  ~~  ~~~  ~~~   ~~  ~~~~  ~~   ~~~  ~~~   ~~  ~~~  ~~  ~~  ~~~  ~~~   ~~
 ~~~~   ~~   ~~~~   ~~~   ~~   ~~~~   ~~   ~~~~   ~~~  ~~ ~~~~   ~~   ~~~~
```

Never set `--partition`: the account and the constraint select it. On the partitions below, a job is **never preempted**,
it only stops when its `--time` is reached or when its GPUs stay underused.

# CPU

| Account                | Constraint | CPUs / node | `--mem` (full node) | Group cap                   |
|------------------------|------------|------------:|--------------------:|-----------------------------|
| `torch_pr_347_general` | –          | 128         | `480G`              | None (limits per user only) |

# GPU

| Account                | Constraint | CPUs / node | `--mem` (full node) | Group cap               | GPU          | GPUs / node | Memory / GPU | CPUs / GPU |
|------------------------|------------|------------:|--------------------:|-------------------------|--------------|------------:|-------------:|-----------:|
| `torch_pr_347_courant` | `h200`     | 128         | `1900G`             | 88 GPUs (all Courant)   | H200         | 8           | 141 GB       | 16         |
| `torch_pr_347_courant` | `l40s`     | 128         | `480G`              | 52 GPUs (all Courant)   | L40S         | 4           | 48 GB        | 32         |
| `torch_pr_347_courant` | `rtx6000`  | 128         | `1400G`             | 8 GPUs (all Courant)    | RTX Pro 6000 | 8           | 96 GB        | 16         |
| `torch_pr_347_lzanna`  | `rtx6000`  | 128         | `1400G`             | **8 GPUs (whole lab)**  | RTX Pro 6000 | 8           | 96 GB        | 16         |

Note: H200 and L40S are also reachable with `torch_pr_347_general` (public, 24 and 208 GPUs for the whole cluster).

# Limits per user

| `--time` | GPUs    | CPUs  |
|----------|--------:|------:|
| ≤ 48 h   | **16**  | 3000  |
| ≤ 7 days | **4**   | 1000  |

# Cancellation

- GPU utilization below **50 %** (L40S, RTX Pro 6000) or **60 %** (H200).
- `--time` reached.

# Examples

**1 GPU**, its share of an H200 node.

```
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=237G
#SBATCH --time=48:00:00
```

**8 GPUs**, a full H200 node, one process per GPU.

```
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=h200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=1900G
#SBATCH --time=48:00:00
```

**16 GPUs**, the maximum per user, two full H200 nodes (`--gres` and `--mem` being per node).

```
#SBATCH --account=torch_pr_347_courant
#SBATCH --constraint=h200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=1900G
#SBATCH --time=48:00:00
```

# Jobs

Two job files run everything, their resources being chosen when submitting (the options of `sbatch` replace those of
the file), from the root of the repository:

| File                       | What                                                                                   |
|----------------------------|----------------------------------------------------------------------------------------|
| `cluster/jobs/train.sbatch` | A training on every GPU of the job (one process per GPU, one or several nodes). The job that resumes it is submitted at once and dropped if the training ends. |
| `cluster/jobs/task.sbatch`  | Any other script, on CPUs (default) or on one GPU, alone or as a job array whose index replaces `{task}`. |

A training stops by itself after its time budget (`time_budget`, summed over its jobs) or once its validation
stopped moving: (max − min) / mean of the last `stopping_window` validations below `stopping_threshold`, for every
metric of `stopping_metrics` (the validation loss by default; for the processor, the CRPS with every observation and
the CRPS with none). Every job of a training resumes its model, its averaged weights, optimizer, scheduler and
counters. Its losses and a few fields are saved at each validation in `<run>/monitor/`.

| Option of `Training`  | What                                                                                       |
|-----------------------|--------------------------------------------------------------------------------------------|
| `ema_decay`           | Decay of the exponential moving average of the weights: the average is validated and saved in `best-validation/`, hence used by the diagnostics, the encoding and the evaluation. |
| `schedule`            | `cosine` (linear warm-up over `warmup_steps`, then cosine decay until `steps_update`) or `inverse_sqrt` (warm-up, peak kept until `reference_steps`, then ∝ 1/√update, as in EDM2). |
| `sharding`            | One process per GPU with the model copied (DDP, default) or sharded (FSDP).                  |
| `freeze` (in `State`) | Freezes the weights loaded from `initial_weights`: only the others are trained.              |

```
# 1. Fake observations (CPU), then their check on a few days
sbatch --array=0-63 cluster/jobs/task.sbatch data python -u fake_observations.py --style l4 --task {task} --tasks 64
sbatch --array=0-63 cluster/jobs/task.sbatch data python -u fake_observations.py --style l3 --task {task} --tasks 64

# 2. Autoencoders: one job per variable (index 0 to 3 of the grid), the fine-tuning of GLORYS, the full resolution
sbatch cluster/jobs/train.sbatch autoencoders observations/fake-l4.yml 0
sbatch cluster/jobs/train.sbatch autoencoders glorys-c4/finetune.yml
sbatch --nodes=2 --ntasks-per-node=8 --gres=gpu:8 --constraint=h200 --mem=1900G cluster/jobs/train.sbatch autoencoders glorys/train.yml
#    (glorys/train.yml trains the new deep stages and the output block together; glorys/train-stages.yml then
#    glorys/train-head.yml train them one after the other)

# 3. Diagnostics of an autoencoder: scores on GPUs, then the table and the figures on CPUs
GPU="--account=torch_pr_347_courant --gres=gpu:1 --constraint=l40s --mem=100G"
sbatch $GPU --array=0-7 cluster/jobs/task.sbatch autoencoders python -u diagnose.py --run <run> --task {task} --tasks 8
sbatch $GPU cluster/jobs/task.sbatch autoencoders python -u diagnose.py --run <run> --animate 32
sbatch cluster/jobs/task.sbatch autoencoders python -u diagnose.py --run <run> --aggregate

# 4. Latents of an autoencoder (run again once every task ended, for the statistics)
sbatch $GPU --array=0-7 cluster/jobs/task.sbatch autoencoders python -u encode.py --run <run> --task {task} --tasks 8

# 5. Processor, the folders of the latents being written in its configuration
sbatch --ntasks-per-node=8 --gres=gpu:8 --constraint=h200 --mem=1900G cluster/jobs/train.sbatch processor-meanflow fake-l4.yml

# 6. Diagnostics of a processor
sbatch $GPU --array=0-7 cluster/jobs/task.sbatch processor-meanflow python -u evaluate.py --run <run> --task {task} --tasks 8
sbatch cluster/jobs/task.sbatch processor-meanflow python -u evaluate.py --run <run> --aggregate
```

The cap of GPUs per user of the jobs up to 48 h changes with the load of the cluster (16, 2 or even 0 on some days):
when a job waits with `QOSMaxGRESPerUser`, the same job with `--time` above 48 h runs on at most 4 GPUs.
