"""Automated grid search runner for Transformer vs LSTM comparison on SST-2 (15 epochs).

Logs epoch-by-epoch learning trajectories and best-model summaries to CSV/JSON
to support plotting (train/val acc, overfitting gap, throughput) and comparison tables.
"""

import argparse
import csv
import json
import time
from pathlib import Path

from train_sst2 import run_pipeline

RESULTS_DIR = Path(__file__).parent / "results"
EPOCHS_CSV = RESULTS_DIR / "grid_search_epochs.csv"
SUMMARY_CSV = RESULTS_DIR / "grid_search_summary.csv"
JSON_LOG = RESULTS_DIR / "grid_search_results.json"
TABLE_MD = RESULTS_DIR / "summary_table.md"


def init_csv_files() -> set[str]:
    """Initialise CSV files if they do not exist and return set of completed run IDs."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed_runs = set()

    if not SUMMARY_CSV.exists():
        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "run_id", "model_type", "tokenizer", "vocab_size", "pooling", "dropout",
                "epochs", "best_epoch", "best_val_acc", "val_loss_at_best",
                "train_acc_at_best", "overfitting_gap_at_best", "final_train_acc",
                "final_val_acc", "final_overfitting_gap", "avg_throughput_sps", "total_time_s"
            ])
    else:
        with open(SUMMARY_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                completed_runs.add(row["run_id"])

    if not EPOCHS_CSV.exists():
        with open(EPOCHS_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "run_id", "model_type", "tokenizer", "vocab_size", "pooling", "dropout",
                "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                "overfitting_gap", "throughput_sps", "epoch_time_s", "learning_rate", "is_best"
            ])

    return completed_runs


def generate_markdown_summary(summary_csv_path: Path, output_md_path: Path) -> None:
    """Generate a clean Markdown table ranking best models by validation accuracy."""
    if not summary_csv_path.exists():
        return

    rows = []
    with open(summary_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    if not rows:
        return

    # Sort by best_val_acc descending
    rows.sort(key=lambda r: float(r["best_val_acc"]), reverse=True)

    lines = [
        "# SST-2 Grid Search: Transformer vs LSTM Model Comparison",
        "",
        f"*Total completed runs: {len(rows)}*",
        "",
        "| Rank | Model | Tokenizer | Vocab | Pooling | Dropout | Best Epoch | Best Val Acc | Val Loss | Train Acc | Overfit Gap | Throughput (sps) | Duration |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for rank, r in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | `{r['model_type']}` | `{r['tokenizer']}` | {r['vocab_size']} | "
            f"`{r['pooling']}` | {r['dropout']} | {r['best_epoch']}/{r['epochs']} | "
            f"**{float(r['best_val_acc']):.2f}%** | {float(r['val_loss_at_best']):.4f} | "
            f"{float(r['train_acc_at_best']):.2f}% | {float(r['overfitting_gap_at_best']):+.2f}% | "
            f"{float(r['avg_throughput_sps']):.1f} | {float(r['total_time_s']):.1f}s |"
        )

    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def build_experiment_queue() -> list[dict]:
    """Define the 54-run grid comparing Transformer vs LSTM across tokenizers, poolings, and dropouts."""
    tokenizers = [
        ("bpe", 1000),
        ("bpe", 3000),
        ("gpt2", 50257),
    ]
    dropouts = [0.0, 0.1, 0.25]
    queue = []

    # 1. Transformer (mean_max, max, mean) x 3 tokenizers x 3 dropouts = 27 runs
    for tok_type, v_size in tokenizers:
        for pool in ["mean_max", "max", "mean"]:
            for drop in dropouts:
                queue.append({
                    "run_id": f"transformer_{tok_type}_{v_size}_{pool}_drop{drop}",
                    "model": "transformer",
                    "tokenizer": tok_type,
                    "vocab_size": v_size,
                    "pooling": pool,
                    "dropout": drop,
                })

    # 2. LSTM (last, mean_max, mean, max) x 3 tokenizers x 3 dropouts = 36 runs
    for tok_type, v_size in tokenizers:
        for pool in ["last", "mean_max", "mean", "max"]:
            for drop in dropouts:
                queue.append({
                    "run_id": f"lstm_{tok_type}_{v_size}_{pool}_drop{drop}",
                    "model": "lstm",
                    "tokenizer": tok_type,
                    "vocab_size": v_size,
                    "pooling": pool,
                    "dropout": drop,
                })

    return queue


def main():
    parser = argparse.ArgumentParser(description="Run 15-epoch grid search on SST-2.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs per run (default: 15).")
    parser.add_argument("--lstm-epochs", type=int, default=6, help="Fixed number of epochs for LSTM runs (default: 6).")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional sample limit for quick dry-run testing.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Optional sample limit for quick validation testing.")
    parser.add_argument("--model-filter", type=str, default=None, help="Filter queue to a specific model type (e.g. lstm).")
    parser.add_argument("--pooling-filter", type=str, default=None, help="Filter queue to a specific pooling mode (e.g. max).")
    args = parser.parse_args()

    completed_runs = init_csv_files()
    queue = build_experiment_queue()

    # Apply strict filters if specified
    if args.model_filter:
        queue = [cfg for cfg in queue if cfg["model"] == args.model_filter]
    if args.pooling_filter:
        queue = [cfg for cfg in queue if cfg["pooling"] == args.pooling_filter]

    total_runs = len(queue)

    print("=" * 80)
    print(f"  SST-2 GRID SEARCH: TRANSFORMER vs LSTM ({args.epochs} EPOCHS)")
    print(f"  Total planned runs:      {total_runs}")
    print(f"  Already completed runs:  {len(completed_runs)}")
    print(f"  Remaining runs:          {total_runs - len(completed_runs)}")
    print(f"  Results directory:       {RESULTS_DIR}")
    print("=" * 80)

    start_all = time.time()
    all_results = {}
    if JSON_LOG.exists():
        try:
            with open(JSON_LOG, "r", encoding="utf-8") as f:
                all_results = json.load(f)
        except Exception:
            all_results = {}

    for idx, cfg in enumerate(queue, start=1):
        run_id = cfg["run_id"]
        if run_id in completed_runs:
            print(f"[{idx:02d}/{total_runs:02d}] SKIPPING (Already completed): {run_id}")
            continue

        print(f"\n{'='*80}")
        print(f"[{idx:02d}/{total_runs:02d}] RUNNING: {run_id}")
        print(f"  Model:     {cfg['model']}")
        print(f"  Tokenizer: {cfg['tokenizer']} (vocab={cfg['vocab_size']})")
        print(f"  Pooling:   {cfg['pooling']}")
        print(f"  Dropout:   {cfg['dropout']}")
        epochs_for_run = args.lstm_epochs if cfg["model"] == "lstm" else args.epochs
        print(f"  Epochs:    {epochs_for_run}")
        print(f"{'='*80}")

        t0 = time.time()

        _, summary = run_pipeline(
            epochs=epochs_for_run,
            model_type=cfg["model"],
            tokenizer_type=cfg["tokenizer"],
            vocab_size=cfg["vocab_size"],
            pooling=cfg["pooling"],
            dropout=cfg["dropout"],
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
        )
        run_duration = time.time() - t0

        history = summary["history"]
        best_epoch = summary["best_epoch"]
        best_val_acc = summary["best_val_acc"]
        val_loss_at_best = summary["val_loss_at_best"]
        best_epoch_data = next((h for h in history if h["epoch"] == best_epoch), history[-1])
        final_epoch_data = history[-1]
        avg_throughput = sum(h["throughput_sps"] for h in history) / len(history)

        # 1. Append epoch-level logs incrementally
        with open(EPOCHS_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for h in history:
                writer.writerow([
                    run_id, cfg["model"], cfg["tokenizer"], cfg["vocab_size"], cfg["pooling"], cfg["dropout"],
                    h["epoch"], f"{h['train_loss']:.4f}", f"{h['train_acc']:.2f}",
                    f"{h['val_loss']:.4f}", f"{h['val_acc']:.2f}", f"{h['overfitting_gap']:.2f}",
                    f"{h['throughput_sps']:.1f}", f"{h['epoch_time_s']:.1f}",
                    f"{h['learning_rate']:.6e}", h["is_best"]
                ])
                f.flush()

        # 2. Append run summary incrementally
        with open(SUMMARY_CSV, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                run_id, cfg["model"], cfg["tokenizer"], cfg["vocab_size"], cfg["pooling"], cfg["dropout"],
                epochs_for_run, best_epoch, f"{best_val_acc:.2f}", f"{val_loss_at_best:.4f}",
                f"{best_epoch_data['train_acc']:.2f}", f"{best_epoch_data['overfitting_gap']:.2f}",
                f"{final_epoch_data['train_acc']:.2f}", f"{final_epoch_data['val_acc']:.2f}",
                f"{final_epoch_data['overfitting_gap']:.2f}", f"{avg_throughput:.1f}", f"{run_duration:.1f}"
            ])
            f.flush()

        # 3. Update JSON log
        all_results[run_id] = {
            "config": cfg,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "val_loss_at_best": val_loss_at_best,
            "train_acc_at_best": best_epoch_data["train_acc"],
            "overfitting_gap_at_best": best_epoch_data["overfitting_gap"],
            "final_epoch": final_epoch_data,
            "avg_throughput_sps": avg_throughput,
            "total_time_s": run_duration,
            "history": history,
        }
        with open(JSON_LOG, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)

        # 4. Refresh markdown summary table
        generate_markdown_summary(SUMMARY_CSV, TABLE_MD)

        completed_runs.add(run_id)
        elapsed = time.time() - start_all
        remaining_runs = total_runs - len(completed_runs)
        avg_time_per_run = elapsed / len(completed_runs)
        est_remaining_sec = remaining_runs * avg_time_per_run

        print(f"\n✔ FINISHED {run_id} in {run_duration / 60:.1f} min ({run_duration:.1f}s).")
        print(f"  Best Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch}) | Val Loss: {val_loss_at_best:.4f}")
        print(f"  Elapsed: {elapsed / 3600:.2f}h | Est. Remaining: {est_remaining_sec / 3600:.2f}h")

    print("\n" + "=" * 80)
    print("  GRID SEARCH COMPLETED SUCCESSFULLY!")
    print(f"  Summary table saved to: {TABLE_MD}")
    print(f"  Epoch trajectory CSV:   {EPOCHS_CSV}")
    print(f"  Run summary CSV:        {SUMMARY_CSV}")
    print("=" * 80)


if __name__ == "__main__":
    main()
