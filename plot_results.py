import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plot_curves(groups, ylabel, destination):
    """Plot one curve per condition, aggregating seed-level values."""

    figure, axis = plt.subplots(figsize=(9, 5))

    line_styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D", "v", "P"]

    for index, (condition, round_values) in enumerate(sorted(groups.items())):
        rounds = sorted(round_values)
        averages = []
        deviations = []

        for round_id in rounds:
            values = list(round_values[round_id].values())
            averages.append(mean(values))

            deviation = 0.0
            if len(values) > 1:
                deviation = stdev(values)

            deviations.append(deviation)

        (line,) = axis.plot(
            rounds,
            averages,
            linestyle=line_styles[index % len(line_styles)],
            marker=markers[index % len(markers)],
            markerfacecolor="none",
            markersize=8,
            markeredgewidth=1.5,
            linewidth=1.8,
            label=condition.replace("_", " "),
        )

        lower = [
            average - deviation for average, deviation in zip(averages, deviations)
        ]
        upper = [
            average + deviation for average, deviation in zip(averages, deviations)
        ]

        axis.fill_between(
            rounds,
            lower,
            upper,
            color=line.get_color(),
            alpha=0.15,
        )

    axis.set_xlabel("Communication round")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()

    figure.savefig(destination.with_suffix(".png"), dpi=200)
    figure.savefig(destination.with_suffix(".pdf"))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["validation", "humanevalpack"],
        default="validation",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    outputs = project_dir / "outputs"

    # Metric -> condition -> round -> seed -> value.
    metrics = {
        "pass_at_1": defaultdict(lambda: defaultdict(dict)),
        "pass_at_5": defaultdict(lambda: defaultdict(dict)),
    }

    # Refuse to combine evaluations with different generation settings.
    settings_signature = None

    # Within a seed, every condition/round must use identical task IDs.
    task_sets = {}
    evaluation_count = 0

    pattern = f"seed_*/*/round_*/evaluation/{args.dataset}/summary.json"

    for path in sorted(outputs.glob(pattern)):
        summary = json.loads(path.read_text(encoding="utf-8"))

        if summary["smoke_test"]:
            continue

        signature = (
            summary["temperature"],
            summary["top_p"],
            summary["max_new_tokens"],
            summary["candidates_per_task"],
            summary["timeout_seconds"],
        )

        if settings_signature is None:
            settings_signature = signature
        elif signature != settings_signature:
            raise ValueError(f"Incompatible evaluation settings found in {path}")

        seed = summary["seed"]
        task_ids = tuple(summary["task_ids"])

        if seed in task_sets and task_sets[seed] != task_ids:
            raise ValueError(f"Evaluation task mismatch within seed {seed}: {path}")
        task_sets[seed] = task_ids

        # HumanEvalPack should be the same benchmark across all seeds.
        if args.dataset == "humanevalpack":
            if any(ids != task_ids for ids in task_sets.values()):
                raise ValueError("HumanEvalPack task sets differ across seeds.")

        condition = summary["condition"]
        round_id = summary["round"]

        for metric in metrics:
            seed_values = metrics[metric][condition][round_id]

            if seed in seed_values:
                raise ValueError(
                    f"Duplicate evaluation for {condition}, "
                    f"round {round_id}, seed {seed}"
                )

            # Display pass metrics as percentages.
            seed_values[seed] = 100 * summary[metric]

        evaluation_count += 1

    if evaluation_count == 0:
        raise RuntimeError(
            f"No completed {args.dataset} evaluations found. "
            "Run evaluate.py without --limit first."
        )

    figure_dir = project_dir / "report" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    for metric, groups in metrics.items():
        for condition, rounds in sorted(groups.items()):
            counts = {
                round_id: len(values) for round_id, values in sorted(rounds.items())
            }
            print(f"{metric}, {condition}: seed counts by round {counts}")

        label = metric.replace("_at_", "@") + " (%)"

        plot_curves(
            groups,
            label,
            figure_dir / f"{args.dataset}_{metric}",
        )

    # First average malicious-client perturbations within each seed/round.
    # Then plot the mean and standard deviation across seeds.
    perturbations = defaultdict(lambda: defaultdict(dict))

    for path in sorted(outputs.glob("seed_*/*/training_metrics.jsonl")):
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))

        if config["attack"] == "clean":
            continue

        seed = config["seed"]
        condition = path.parent.name
        per_round = defaultdict(list)

        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue

                record = json.loads(line)

                if record["malicious"]:
                    per_round[record["round"]].append(record["relative_perturbation"])

        for round_id, values in per_round.items():
            # Exclude rounds with incomplete malicious-client logging.
            if len(values) == config["malicious_clients"]:
                perturbations[condition][round_id][seed] = mean(values)

    if perturbations:
        plot_curves(
            perturbations,
            "Relative update perturbation",
            figure_dir / "relative_perturbation",
        )

    print(f"\nFigures saved to: {figure_dir}")


if __name__ == "__main__":
    main()
