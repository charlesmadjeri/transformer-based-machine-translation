import argparse
import json

from experiments.context import prepare_context
from experiments.task0_baseline import run_task0
from experiments.task1_custom_mha import run_task1
from experiments.task2_attention_viz import run_task2
from shared.artifacts import write_comparison_report, write_run_status


def parse_args():
    parser = argparse.ArgumentParser(description="Assignment 2 translation experiments")
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "task0", "task1", "task2"],
        help="Run full pipeline or a single assignment task",
    )
    parser.add_argument("--run-id", default=None, help="Unique run identifier")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--sample-count", type=int, default=5)
    parser.add_argument("--results-root", default=None, help="Run output root")
    
    return parser.parse_args()


def main():
    args = parse_args()
    context = prepare_context(args)
    write_run_status(context.run_dir, "running")

    try:
        baseline_result = None
        custom_model = None
        custom_result = None

        if args.mode in ("all", "task0"):
            baseline_result = run_task0(context, args.epochs)

        if args.mode in ("all", "task1", "task2"):
            custom_model, custom_result = run_task1(context, args.epochs)

        if args.mode == "all":
            all_results = [baseline_result, custom_result]
            report_path = context.run_dir / "artifacts" / "task0_task1_results.md"
            json_path = context.run_dir / "artifacts" / "task0_task1_results.json"
            write_comparison_report(all_results, report_path)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)

        if args.mode in ("all", "task2"):
            run_task2(context, args.epochs, custom_model=custom_model)

        write_run_status(context.run_dir, "completed")
        print(f"Run directory: {context.run_dir}")
    except Exception as exc:
        write_run_status(context.run_dir, "failed", note=str(exc))
        raise


if __name__ == "__main__":
    main()
