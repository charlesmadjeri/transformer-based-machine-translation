from experiments.context import build_parser, prepare_context
from experiments.task1_custom_mha import run_task1
from shared.artifacts import write_run_status
from shared.visualization import pick_sentence_for_heatmap, plot_attention_heatmap


def run_task2(context, epochs, custom_model=None):
    if custom_model is None:
        custom_model, _ = run_task1(context, epochs)

    heatmap_sentence = pick_sentence_for_heatmap(context.sample_sentences)
    heatmap_path = context.run_dir / "artifacts" / "attention_head0_heatmap.png"
    plot_attention_heatmap(
        heatmap_sentence,
        custom_model,
        spa_vectorization=context.spa_vectorization,
        eng_vectorization=context.eng_vectorization,
        out_path=heatmap_path,
    )

    return heatmap_path


def main():
    parser = build_parser("Task 2 - Attention visualization experiment")
    args = parser.parse_args()
    context = prepare_context(args)
    
    write_run_status(context.run_dir, "running")
    try:
        run_task2(context, args.epochs)
        write_run_status(context.run_dir, "completed")
        print(f"Run directory: {context.run_dir}")
    except Exception as exc:
        write_run_status(context.run_dir, "failed", note=str(exc))
        raise


if __name__ == "__main__":
    main()
