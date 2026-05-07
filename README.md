# Assignment 2 - Spanish to English Translation

Transformer-based machine translation project

## Runtime requirements

This project is aligned to the compute-server stack (`tf.keras` with TensorFlow 2.14).

- Python 3.10+
- TensorFlow 2.14.0
- NumPy `<2.0`
- Matplotlib (for Task 2 attention heatmap export)

## Conda setup and install:

```bash
conda create -n dl-3-11 python=3.11
conda activate dl-3-11

python3 -m pip install -r requirements.txt
```

## Venv setup and install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Project structure

- `experiments/task0_baseline.py` - Task 0 baseline experiment
- `experiments/task1_custom_mha.py` - Task 1 custom MHA experiment
- `experiments/task2_attention_viz.py` - Task 2 attention visualization
- `experiments/run_translation.py` - CLI entrypoint (`--mode all|task0|task1|task2`)
- `experiments/context.py` - dataset, vectorizers, run directory, shared CLI flags
- `shared/` - runtime, data, models, artifacts, visualization modules
- `scripts/push.py` - sync + submit Slurm job
- `scripts/check.py` - monitor jobs + pull results
- `report.md` - concise assignment report

## Run locally

```bash
python3 -m experiments.task0_baseline --epochs 1 --sample-count 3
python3 -m experiments.task1_custom_mha --epochs 1 --sample-count 3
python3 -m experiments.task2_attention_viz --epochs 1 --sample-count 3
```

Run the full pipeline in one go:

```bash
python3 -m experiments.run_translation --mode all --epochs 1 --sample-count 3
```

## Run on compute server

```bash
python3 scripts/push.py --server <ssh-alias> --epochs 1 --sample-count 3
```

Force new run (otherwise it resumes latest incomplete run):

```bash
python3 scripts/push.py --server <ssh-alias> --epochs 30 --sample-count 5 --new-run
```

Bootstrap missing Python packages on the server before training (`keras==2.14.0` and `matplotlib`; TensorFlow is expected to already match the node image—see `requirements.txt` for the full local stack):

```bash
python3 scripts/push.py --server <ssh-alias> --epochs 30 --sample-count 5 --new-run --install-deps
```

## Monitor and pull results

```bash
python3 scripts/check.py --server <ssh-alias>
python3 scripts/check.py --server <ssh-alias> --pull
```

## TensorBoard

```bash
tensorboard --logdir results
```

## Per-run artifacts

Each run writes to `results/run_<run_id>/`:

- `artifacts/task0_task1_results.md` and `.json`
- `artifacts/attention_head0_heatmap.png` (or skip note)
- `artifacts/run_status.json`, `run_config.json`
- `artifacts/*_history.csv`
- `checkpoints/<model_label>/checkpoint_epoch_*.weights.h5`
- `logs/<model_label>/...` (TensorBoard event files)
