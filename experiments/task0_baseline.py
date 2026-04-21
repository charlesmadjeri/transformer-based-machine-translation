from experiments.context import build_parser, make_decode_fn, prepare_context
from shared.artifacts import train_and_collect_results, write_run_status
from shared.models import BaselineTransformerEncoder, build_transformer


def run_task0(context, epochs):
    model = build_transformer(
        BaselineTransformerEncoder,
        context.config["sequence_length"],
        context.config["vocab_size"],
        context.config["embed_dim"],
        context.config["latent_dim"],
        context.config["num_heads"],
        "transformer_task0_baseline",
    )
    return train_and_collect_results(
        model=model,
        model_label="task0_baseline",
        epochs=epochs,
        run_dir=context.run_dir,
        train_ds=context.train_ds,
        val_ds=context.val_ds,
        sample_sentences=context.sample_sentences,
        decode_fn=make_decode_fn(context),
    )


def main():
    parser = build_parser("Task 0 - Baseline translation experiment")
    args = parser.parse_args()
    context = prepare_context(args)
    write_run_status(context.run_dir, "running")
    
    try:
        run_task0(context, args.epochs)
        write_run_status(context.run_dir, "completed")
        print(f"Run directory: {context.run_dir}")
    except Exception as exc:
        write_run_status(context.run_dir, "failed", note=str(exc))
        raise


if __name__ == "__main__":
    main()
