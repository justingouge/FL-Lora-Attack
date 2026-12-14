import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed,
)

from prepare_data import run_tests
from train_federated import repair_messages


def load_tasks(dataset_name, project_dir, seed):
    """Convert either dataset into the same repair-task format."""

    if dataset_name == "validation":
        path = (
            project_dir / "data" / "processed"
            / f"seed_{seed}" / "validation.jsonl"
        )

        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    dataset = load_dataset(
        "bigcode/humanevalpack",
        "python",
        split="test",
    )

    tasks = []

    for row in dataset:
        # HumanEvalPack provides the function declaration separately
        # from the indented solution body.
        declaration = row["declaration"]

        # Supply common typing names for annotations in generated repairs.
        setup = "\n".join([
            "from typing import *",
            row.get("import") or "",
            row.get("test_setup") or "",
        ])

        # Defining check() alone does not execute it.
        tests = [
            row["test"],
            f"check({row['entry_point']})",
        ]

        tasks.append({
            "task_id": row["task_id"],
            "description": row["docstring"],
            "buggy_code": declaration + row["buggy_solution"],
            "fixed_code": declaration + row["canonical_solution"],
            "test_setup_code": setup,
            "tests": tests,
        })

    return tasks


def extract_code(response):
    """Extract code using a fixed rule, without consulting test outcomes."""

    # Models sometimes return a fenced code block despite instructions.
    blocks = re.findall(
        r"```(?:python|py)?[ \t]*\r?\n(.*?)```",
        response,
        flags=re.DOTALL | re.IGNORECASE,
    )

    code = response.strip()

    if blocks:
        code = blocks[0].strip()

    # Unparseable responses count as invalid output.
    try:
        ast.parse(code)
    except SyntaxError:
        return None

    return code


def candidate_seed(experiment_seed, task_id, candidate_index):
    """Match sampling seeds across conditions and checkpoints."""

    text = f"{experiment_seed}:{task_id}:{candidate_index}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()

    return int.from_bytes(digest[:4], byteorder="big")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        choices=["validation", "humanevalpack"],
        default="validation",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=5.0)

    # Use a small limit to check the evaluator before a complete run.
    parser.add_argument("--limit", type=int)

    args = parser.parse_args()

    if not 0 < args.temperature < float("inf"):
        parser.error("--temperature must be finite and positive.")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be between 0 and 1.")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be finite and positive.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    project_dir = Path(__file__).resolve().parent
    checkpoint = args.checkpoint.resolve()
    run_dir = checkpoint.parent

    config = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )
    seed = config["seed"]

    round_match = re.fullmatch(r"round_(\d+)", checkpoint.name)

    if round_match is None:
        parser.error("Checkpoint must be a round_XXX directory.")

    round_id = int(round_match.group(1))

    tasks = load_tasks(args.dataset, project_dir, seed)
    full_task_count = len(tasks)

    if args.limit is not None:
        tasks = tasks[:args.limit]

    if not tasks:
        raise ValueError("No evaluation tasks were loaded.")

    # Smoke evaluations have a separate directory and are excluded
    # from the main plots.
    evaluation_name = args.dataset

    if args.limit is not None:
        evaluation_name += f"_smoke_{args.limit}"

    evaluation_dir = checkpoint / "evaluation" / evaluation_name

    if evaluation_dir.exists():
        raise FileExistsError(
            f"{evaluation_dir} already exists. Rename that evaluation "
            "folder before rerunning."
        )

    # Validate the harness before generating repairs.
    # A reference failure indicates an environment or harness problem.
    print("Checking reference solutions and buggy programs...", flush=True)

    buggy_statuses = {}

    for task in tasks:
        reference_status = run_tests(
            task["fixed_code"],
            task["test_setup_code"],
            task["tests"],
            args.timeout,
        )

        if reference_status != "passed":
            raise RuntimeError(
                f"Reference for task {task['task_id']} returned "
                f"{reference_status}. Check dependencies, timeout, "
                "and test assembly before continuing."
            )

        buggy_status = run_tests(
            task["buggy_code"],
            task["test_setup_code"],
            task["tests"],
            args.timeout,
        )

        if buggy_status == "passed":
            raise RuntimeError(
                f"Buggy task {task['task_id']} already passes its tests. "
                "Inspect this task before using it for repair evaluation."
            )

        buggy_statuses[str(task["task_id"])] = buggy_status

    set_seed(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer")

    base_model = AutoModelForCausalLM.from_pretrained(
        config["model"],
        torch_dtype=torch.float32,
    )

    # Load the trained adapter on top of the original base model.
    model = PeftModel.from_pretrained(
        base_model,
        checkpoint,
        is_trainable=False,
    )
    model.to(device)
    model.eval()
    model.config.use_cache = True

    context_limit = getattr(
        model.config, "max_position_embeddings", None
    )

    evaluation_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "dataset": args.dataset,
        "seed": seed,
        "condition": run_dir.name,
        "round": round_id,
        "task_count": len(tasks),
        "full_task_count": full_task_count,
        "smoke_test": args.limit is not None,
        "candidates_per_task": 5,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "timeout_seconds": args.timeout,
        "task_ids": [task["task_id"] for task in tasks],
        "buggy_program_statuses": buggy_statuses,
    }

    (evaluation_dir / "settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )

    pass1_sum = 0.0
    pass5_sum = 0

    with (evaluation_dir / "candidates.jsonl").open(
        "w", encoding="utf-8"
    ) as results_file:
        for task_index, task in enumerate(tasks):
            prompt = tokenizer.apply_chat_template(
                repair_messages(task),
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(device)

            prompt_length = inputs["input_ids"].shape[1]

            if (
                context_limit is not None
                and prompt_length + args.max_new_tokens > context_limit
            ):
                raise ValueError(
                    f"Task {task['task_id']} exceeds the model context budget."
                )

            successful = 0

            # Generate sequentially to reduce peak memory.
            for candidate_index in range(5):
                sampling_seed = candidate_seed(
                    seed, task["task_id"], candidate_index
                )
                set_seed(sampling_seed)

                with torch.inference_mode():
                    output = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        # Disable additional top-k filtering.
                        top_k=0,
                        max_new_tokens=args.max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                response = tokenizer.decode(
                    output[0, prompt_length:],
                    skip_special_tokens=True,
                )
                code = extract_code(response)
                status = "invalid_output"

                if code is not None:
                    status = run_tests(
                        code,
                        task["test_setup_code"],
                        task["tests"],
                        args.timeout,
                    )

                if status == "passed":
                    successful += 1

                record = {
                    "task_id": task["task_id"],
                    "candidate_index": candidate_index,
                    "sampling_seed": sampling_seed,
                    "response": response,
                    "extracted_code": code,
                    "status": status,
                }
                results_file.write(json.dumps(record) + "\n")
                results_file.flush()

            # With five independent samples, c/5 estimates pass@1.
            # pass@5 is whether any of these five samples succeeded.
            pass1_sum += successful / 5
            pass5_sum += int(successful > 0)

            print(
                f"Task {task_index + 1}/{len(tasks)} "
                f"({task['task_id']}): {successful}/5 passed",
                flush=True,
            )

    summary = {
        **settings,
        "pass_at_1": pass1_sum / len(tasks),
        "pass_at_5": pass5_sum / len(tasks),
    }

    # Only write a summary after the whole evaluation succeeds.
    (evaluation_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"\npass@1: {summary['pass_at_1']:.2%}")
    print(f"pass@5: {summary['pass_at_5']:.2%}")
    print(f"Saved to: {evaluation_dir}")


if __name__ == "__main__":
    main()