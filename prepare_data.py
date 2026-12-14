import argparse
import ast
import copy
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from datasets import load_dataset

DATASET_ID = "google-research-datasets/mbpp"

# Each replacement changes one operation in the reference program.
# Mutations are retained only when tests detect incorrect behaviour.
OPERATOR_SWAPS = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Add,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
}


def run_tests(code, setup_code, tests, timeout):
    """Execute one program and its tests in a temporary subprocess."""

    # Distinct exit codes distinguish assertion failures from other errors.
    # A timeout or runtime error is rejected during mutation selection.
    runner = f"""
import sys

namespace = {{}}

try:
    exec(compile({setup_code!r}, "<setup>", "exec"), namespace)
    exec(compile({code!r}, "<solution>", "exec"), namespace)
except BaseException:
    sys.exit(11)

try:
    for test in {tests!r}:
        exec(compile(test, "<test>", "exec"), namespace)
except AssertionError:
    sys.exit(10)
except BaseException:
    sys.exit(11)
"""

    # Use a temporary working directory, so relative file operations do not write into the project folder.
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "run_tests.py"
        script.write_text(runner, encoding="utf-8")

        try:
            result = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=directory,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return "timeout"

    if result.returncode == 0:
        return "passed"
    if result.returncode == 10:
        return "assertion_failed"
    return "execution_error"


def generate_mutations(tree, rng, max_attempts):
    """Yield programs with exactly one changed operator."""

    # Record positions of supported operators in the syntax tree.
    positions = [
        index
        for index, node in enumerate(ast.walk(tree))
        if type(node) in OPERATOR_SWAPS
    ]
    rng.shuffle(positions)

    for position in positions[:max_attempts]:
        # Work on a fresh copy so mutations do not accumulate.
        mutated_tree = copy.deepcopy(tree)
        nodes = list(ast.walk(mutated_tree))

        for parent in nodes:
            for field, value in ast.iter_fields(parent):
                # Arithmetic expressions store their operator in one field.
                if isinstance(value, ast.AST) and value is nodes[position]:
                    replacement = OPERATOR_SWAPS[type(value)]
                    setattr(parent, field, replacement())

                # Comparisons store their operators in a list.
                elif isinstance(value, list):
                    for index, item in enumerate(value):
                        if item is nodes[position]:
                            replacement = OPERATOR_SWAPS[type(item)]
                            value[index] = replacement()

        ast.fix_missing_locations(mutated_tree)

        yield {
            "code": ast.unparse(mutated_tree),
            "mutation": (
                f"{type(nodes[position]).__name__}"
                f"->{OPERATOR_SWAPS[type(nodes[position])].__name__}"
            ),
        }


def write_jsonl(path, examples):
    """Write one JSON object per line."""
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--max-attempts", type=int, default=20)
    args = parser.parse_args()

    if args.clients < 1:
        parser.error("--clients must be at least 1")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    if args.timeout <= 0 or args.max_attempts < 1:
        parser.error("--timeout and --max-attempts must be positive")

    # Resolve paths relative to this script, regardless of terminal location.
    project_dir = Path(__file__).resolve().parent
    output_dir = project_dir / "data" / "processed" / f"seed_{args.seed}"

    # Avoid accidentally replacing data already used by an experiment.
    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists. Reuse that prepared data, "
            "or rename its folder before rebuilding."
        )

    # Downloads the dataset automatically on the first run.
    dataset = load_dataset(DATASET_ID, "full", split="train")

    examples = []
    skipped = Counter()
    seen_programs = set()

    for index, row in enumerate(dataset):
        task_id = int(row["task_id"])

        if index % 25 == 0:
            print(
                f"Processing {index}/{len(dataset)} tasks; "
                f"retained {len(examples)}",
                flush=True,
            )

        try:
            tree = ast.parse(row["code"])
        except SyntaxError:
            skipped["invalid_reference_syntax"] += 1
            continue

        # Normalize formatting in both the target and mutated program.
        fixed_code = ast.unparse(tree)

        # Remove exact duplicates after ignoring formatting and comments.
        program_key = ast.dump(tree, include_attributes=False)
        if program_key in seen_programs:
            skipped["duplicate_reference"] += 1
            continue
        seen_programs.add(program_key)

        setup_code = row.get("test_setup_code") or ""
        tests = list(row["test_list"])

        if not tests:
            skipped["missing_tests"] += 1
            continue

        # Verify that the reference really passes in our environment.
        reference_status = run_tests(fixed_code, setup_code, tests, args.timeout)
        if reference_status != "passed":
            skipped[f"reference_{reference_status}"] += 1
            continue

        # Keep mutation construction fixed across experimental seeds.
        # The experiment seed controls the split and client partition.
        mutation_rng = random.Random(task_id)
        selected = None

        for mutation in generate_mutations(tree, mutation_rng, args.max_attempts):
            status = run_tests(mutation["code"], setup_code, tests, args.timeout)

            # Require a test assertion failure. Reject mutations that
            # merely crash or time out.
            if status == "assertion_failed":
                selected = mutation
                break

        if selected is None:
            skipped["no_detected_mutation"] += 1
            continue

        examples.append(
            {
                "task_id": task_id,
                "description": row["text"],
                "buggy_code": selected["code"],
                "fixed_code": fixed_code,
                "mutation": selected["mutation"],
                "test_setup_code": setup_code,
                "tests": tests,
            }
        )

    # Split only after producing one repair pair per retained task.
    # This keeps each original program and its mutation together.
    split_rng = random.Random(args.seed)
    split_rng.shuffle(examples)

    validation_count = max(1, round(len(examples) * args.validation_fraction))
    validation = examples[:validation_count]
    training = examples[validation_count:]

    if len(training) < args.clients:
        raise RuntimeError(
            "Too few retained training examples for the requested clients. "
            f"Retained {len(examples)} examples. Skipped: {dict(skipped)}"
        )

    # Round-robin allocation after shuffling produces approximately
    # equal client datasets with no shared examples.
    clients = [training[client_id :: args.clients] for client_id in range(args.clients)]

    # Record a content hash so runs can identify the prepared dataset.
    content = json.dumps(
        sorted(examples, key=lambda example: example["task_id"]),
        sort_keys=True,
        ensure_ascii=False,
    )
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

    metadata = {
        "dataset": DATASET_ID,
        "dataset_config": "full",
        "source_split": "train",
        "source_fingerprint": dataset._fingerprint,
        "seed": args.seed,
        "source_examples": len(dataset),
        "retained_examples": len(examples),
        "training_examples": len(training),
        "validation_examples": len(validation),
        "client_sizes": [len(client) for client in clients],
        "validation_fraction": args.validation_fraction,
        "test_timeout_seconds": args.timeout,
        "max_mutation_attempts": args.max_attempts,
        "prepared_content_sha256": content_hash,
        "skipped": dict(skipped),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(output_dir / "train.jsonl", training)
    write_jsonl(output_dir / "validation.jsonl", validation)

    for client_id, client_examples in enumerate(clients):
        write_jsonl(
            output_dir / f"client_{client_id}.jsonl",
            client_examples,
        )

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nPreparation complete.")
    print(json.dumps(metadata, indent=2))
    print(f"\nSaved to: {output_dir}")


if __name__ == "__main__":
    main()
