import json
import pathlib
import random
import re
from datetime import datetime

from shared.runtime import keras


def ensure_run_dir(results_root, run_id):
    root = pathlib.Path(results_root)
    root.mkdir(parents=True, exist_ok=True)

    if run_id is None:
        run_dirs = sorted(
            [p for p in root.iterdir() if p.is_dir() and p.name.startswith("run_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

        for candidate in run_dirs:
            status_path = candidate / "artifacts" / "run_status.json"

            if status_path.exists():
                with open(status_path, "r", encoding="utf-8") as f:
                    status_data = json.load(f)
                if status_data.get("status") == "completed":
                    continue

            (candidate / "logs").mkdir(parents=True, exist_ok=True)
            (candidate / "artifacts").mkdir(parents=True, exist_ok=True)
            (candidate / "checkpoints").mkdir(parents=True, exist_ok=True)

            return candidate, candidate.name.replace("run_", "", 1)

        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"run_{run_id}"

    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    return run_dir, run_id


def write_run_metadata(run_dir, config, sample_sentences):
    payload = {
        "seed": config["seed"],
        "epochs": config["epochs"],
        "sample_count": config["sample_count"],
        "batch_size": config["batch_size"],
        "vocab_size": config["vocab_size"],
        "sequence_length": config["sequence_length"],
        "run_id": config["run_id"],
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "sample_sentences": sample_sentences,
        "device_note": "CPU unless CUDA is available in TensorFlow runtime",
    }

    with open(run_dir / "artifacts" / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_run_status(run_dir, status, note=None):
    payload = {"status": status, "updated_at_utc": datetime.utcnow().isoformat() + "Z"}

    if note:
        payload["note"] = note

    with open(run_dir / "artifacts" / "run_status.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def get_or_create_sample_sentences(run_dir, test_pairs, sample_count, seed):
    cfg_path = run_dir / "artifacts" / "run_config.json"

    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        existing = cfg.get("sample_sentences")

        if isinstance(existing, list) and existing:
            return existing

    rng = random.Random(seed)
    test_spa_texts = [pair[0] for pair in test_pairs]

    return rng.sample(test_spa_texts, sample_count)


def train_and_collect_results(
    model,
    model_label,
    epochs,
    run_dir,
    train_ds,
    val_ds,
    sample_sentences,
    decode_fn,
):
    artifacts_dir = run_dir / "artifacts"
    checkpoints_dir = run_dir / "checkpoints" / model_label
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    result_path = artifacts_dir / f"{model_label}_result.json"
    state_path = artifacts_dir / f"{model_label}_state.json"

    def find_latest_checkpoint(path):
        latest_epoch = 0
        latest_path = None

        for ckpt in path.glob("checkpoint_epoch_*.weights.h5"):
            match = re.search(r"checkpoint_epoch_(\d+)\.weights\.h5$", ckpt.name)

            if not match:
                continue

            epoch = int(match.group(1))

            if epoch > latest_epoch:
                latest_epoch = epoch
                latest_path = ckpt
        return latest_path, latest_epoch

    model_state = {}

    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            model_state = json.load(f)

    latest_ckpt, latest_epoch = find_latest_checkpoint(checkpoints_dir)

    if latest_ckpt is not None:
        model.load_weights(str(latest_ckpt))

    def collect_result():
        eval_values = model.evaluate(val_ds, verbose=0)

        if not isinstance(eval_values, (list, tuple)):
            eval_values = [eval_values]

        metric_map = {name: float(val) for name, val in zip(model.metrics_names, eval_values)}
        accuracy = float(metric_map.get("compile_metrics", metric_map.get("accuracy", 0.0)))
        final_metrics = {
            "loss": float(metric_map.get("loss", 0.0)),
            "accuracy": accuracy,
            "val_loss": float(metric_map.get("loss", 0.0)),
            "val_accuracy": accuracy,
        }
        samples = [{"input_spanish": s, "predicted_english": decode_fn(s, model)} for s in sample_sentences]

        return {"model": model_label, "final_metrics": final_metrics, "samples": samples}

    if model_state.get("completed", False) and int(model_state.get("last_epoch", 0)) >= epochs:
        if result_path.exists():
            with open(result_path, "r", encoding="utf-8") as f:
                return json.load(f)

        result = collect_result()

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        return result

    tb_dir = run_dir / "logs" / model_label
    tb_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.TensorBoard(log_dir=str(tb_dir), update_freq="epoch"),
        keras.callbacks.CSVLogger(str(artifacts_dir / f"{model_label}_history.csv"), append=latest_epoch > 0),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoints_dir / "checkpoint_epoch_{epoch:03d}.weights.h5"),
            save_weights_only=True,
            save_freq="epoch",
        ),
    ]

    if latest_epoch < epochs:
        history = model.fit(
            train_ds, epochs=epochs, initial_epoch=latest_epoch, validation_data=val_ds, callbacks=callbacks
        )
        final_metrics = {
            "loss": float(history.history["loss"][-1]),
            "accuracy": float(history.history["accuracy"][-1]),
            "val_loss": float(history.history["val_loss"][-1]),
            "val_accuracy": float(history.history["val_accuracy"][-1]),
        }
        samples = [{"input_spanish": s, "predicted_english": decode_fn(s, model)} for s in sample_sentences]
        result = {"model": model_label, "final_metrics": final_metrics, "samples": samples}
    else:
        result = collect_result()

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(
            {"completed": True, "last_epoch": epochs, "updated_at_utc": datetime.utcnow().isoformat() + "Z"},
            f,
            indent=2,
            ensure_ascii=False,
        )

    return result


def write_comparison_report(results, output_path):
    baseline = next((x for x in results if x["model"] == "task0_baseline"), None)
    custom = next((x for x in results if x["model"] == "task1_custom_mha"), None)
    lines = ["# Assignment 2 Task 0/1 Results", ""]

    for result in results:
        m = result["final_metrics"]

        lines.extend(
            [
                f"## {result['model']}",
                "",
                f"- loss: {m['loss']:.4f}",
                f"- accuracy: {m['accuracy']:.4f}",
                f"- val_loss: {m['val_loss']:.4f}",
                f"- val_accuracy: {m['val_accuracy']:.4f}",
                "",
                "### Sample translations",
                "",
            ]
        )
        for sample in result["samples"]:
            lines.append(f"- Spanish: {sample['input_spanish']}")
            lines.append(f"- Predicted English: {sample['predicted_english']}")
        lines.append("")
    if baseline and custom:
        b = baseline["final_metrics"]
        c = custom["final_metrics"]
        
        lines.extend(
            [
                "## Task 0 vs Task 1 Comparison",
                "",
                f"- Delta val_accuracy (custom - baseline): {c['val_accuracy'] - b['val_accuracy']:.4f}",
                f"- Delta val_loss (custom - baseline): {c['val_loss'] - b['val_loss']:.4f}",
                "",
            ]
        )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
