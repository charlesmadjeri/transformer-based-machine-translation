# Assignment 2 Run Workflow

This setup mirrors your Assignment-1 utility flow and creates one folder per run.

## Run Layout

Each run writes to:

- `results/run_<run_id>/logs/`
  - `task0_baseline/` TensorBoard logs
  - `task1_custom_mha/` TensorBoard logs
- `results/run_<run_id>/artifacts/`
  - `run_config.json`
  - `task0_task1_results.md`
  - `task0_task1_results.json`
  - `task0_baseline_history.csv`
  - `task1_custom_mha_history.csv`
  - `attention_head0_heatmap.png`
- `results/slurm_<run_id>_<jobid>.out`

## Local Quick Test

From `assignement-2`:

```bash
python3 Lab2_machine_translation-1.py --epochs 1 --sample-count 3
```

## Submit to Compute Server

```bash
python3 scripts/push.py --server <ssh-alias> --epochs 20 --sample-count 5
```

Default behavior: resume latest incomplete run.  
To force a fresh run:

```bash
python3 scripts/push.py --server <ssh-alias> --epochs 20 --new-run
```

If the compute environment is missing `matplotlib`, either:

- rely on graceful skip (training still completes; a skip note is saved), or
- install at job start:

```bash
python3 scripts/push.py --server <ssh-alias> --epochs 20 --install-matplotlib
```

If the compute environment is missing optional plotting deps, install them at submit time:

```bash
python3 scripts/push.py --server <ssh-alias> --epochs 20 --install-deps
```

## Check Jobs / Pull Results

```bash
python3 scripts/check.py --server <ssh-alias>
python3 scripts/check.py --server <ssh-alias> --pull
```

## TensorBoard

After pulling results:

```bash
tensorboard --logdir results
```

Then open the shown local URL and inspect:

- `run_<id>/logs/task0_baseline`
- `run_<id>/logs/task1_custom_mha`
