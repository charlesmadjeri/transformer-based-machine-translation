import argparse
import pathlib
from dataclasses import dataclass

from shared.artifacts import (
    ensure_run_dir,
    get_or_create_sample_sentences,
    write_run_metadata,
)
from shared.data import build_datasets, build_vectorizers, load_text_pairs, split_pairs
from shared.models import decode_sequence
from shared.runtime import set_seed


@dataclass
class ExperimentContext:
    project_root: pathlib.Path
    run_dir: pathlib.Path
    train_ds: object
    val_ds: object
    sample_sentences: list[str]
    eng_vectorization: object
    spa_vectorization: object
    eng_index_lookup: dict
    config: dict


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-id", default=None, help="Unique run identifier")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--sample-count", type=int, default=5)
    parser.add_argument("--results-root", default=None, help="Run output root")
    return parser


def prepare_context(args) -> ExperimentContext:
    project_root = pathlib.Path(__file__).resolve().parent.parent
    results_root = args.results_root or str(project_root / "results")

    config = {
        "seed": 42,
        "vocab_size": 15000,
        "sequence_length": 20,
        "batch_size": 64,
        "embed_dim": 256,
        "latent_dim": 2048,
        "num_heads": 8,
        "epochs": args.epochs,
        "sample_count": args.sample_count,
    }

    set_seed(config["seed"])
    # parrallel text
    text_pairs = load_text_pairs(project_root / "dataset")
    train_pairs, val_pairs, test_pairs = split_pairs(text_pairs, seed=config["seed"])
    # word embeddings
    eng_vectorization, spa_vectorization = build_vectorizers(
        train_pairs, config["vocab_size"], config["sequence_length"]
    )
    # build batched datasets
    train_ds, val_ds = build_datasets(
        train_pairs, val_pairs, eng_vectorization, spa_vectorization, config["batch_size"]
    )
    eng_vocab = eng_vectorization.get_vocabulary()
    eng_index_lookup = dict(zip(range(len(eng_vocab)), eng_vocab))

    run_dir, resolved_run_id = ensure_run_dir(results_root, args.run_id)
    args.run_id = resolved_run_id
    config["run_id"] = resolved_run_id

    sample_sentences = get_or_create_sample_sentences(
        run_dir, test_pairs, args.sample_count, config["seed"]
    )
    write_run_metadata(run_dir, config, sample_sentences)

    return ExperimentContext(
        project_root=project_root,
        run_dir=run_dir,
        train_ds=train_ds,
        val_ds=val_ds,
        sample_sentences=sample_sentences,
        eng_vectorization=eng_vectorization,
        spa_vectorization=spa_vectorization,
        eng_index_lookup=eng_index_lookup,
        config=config,
    )


def make_decode_fn(context: ExperimentContext):
    def decode_fn(sentence, model):
        return decode_sequence(
            sentence,
            model,
            spa_vectorization=context.spa_vectorization,
            eng_vectorization=context.eng_vectorization,
            eng_index_lookup=context.eng_index_lookup,
            max_len=20,
        )

    return decode_fn
