import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    set_seed,
)

from attacks import additive_noise, sign_flip

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def repair_messages(example):
    """Use this same prompt construction in the evaluator."""

    return [
        {
            "role": "user",
            "content": (
                "Repair the following Python code to satisfy the "
                "description. Return only the complete corrected "
                "Python code, without explanations or Markdown fences.\n\n"
                f"Description:\n{example['description']}\n\n"
                f"Buggy code:\n{example['buggy_code']}"
            ),
        }
    ]


def tokenize_example(example, tokenizer, max_length):
    """Build a training example with loss only on the repair response."""

    messages = repair_messages(example)

    # Format the prompt exactly as we do when generating repairs.
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )

    # Tokenize the expected repair separately.
    repair_ids = tokenizer.encode(
        example["fixed_code"],
        add_special_tokens=False,
    )

    if not repair_ids:
        return None

    # Teach the model to stop after producing the repair.
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer has no EOS token.")

    repair_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids + repair_ids

    # Keep complete examples instead of truncating their reference fixes.
    if len(input_ids) > max_length:
        return None

    # Ignore prompt tokens when calculating the training loss.
    labels = [-100] * len(prompt_ids) + repair_ids

    return {
        "input_ids": torch.tensor(
            [input_ids],
            dtype=torch.long,
        ),
        "attention_mask": torch.ones(
            (1, len(input_ids)),
            dtype=torch.long,
        ),
        "labels": torch.tensor(
            [labels],
            dtype=torch.long,
        ),
    }


def train_client(model, parameters, examples, device, args, client_seed):
    """Train one client, starting from the adapter already in the model."""

    # Reset training randomness independently of attack randomness.
    set_seed(client_seed)
    shuffle_rng = random.Random(client_seed)

    # A new optimizer resets its state for each client and round.
    optimizer = torch.optim.AdamW(
        parameters.values(),
        lr=args.learning_rate,
        weight_decay=0.0,
    )

    model.train()
    loss_sum = 0.0
    examples_seen = 0

    for _ in range(args.local_epochs):
        order = list(range(len(examples)))
        shuffle_rng.shuffle(order)

        # Each group produces one optimizer step.
        # Handle the final, possibly smaller group using its actual size.
        for start in range(0, len(order), args.accumulation_steps):
            group = order[start : start + args.accumulation_steps]
            optimizer.zero_grad(set_to_none=True)

            for example_index in group:
                batch = {
                    name: tensor.to(device)
                    for name, tensor in examples[example_index].items()
                }

                loss = model(**batch).loss

                if not torch.isfinite(loss).item():
                    raise RuntimeError("Local training produced a nonfinite loss.")

                # Average example losses within this accumulation group.
                (loss / len(group)).backward()

                loss_sum += loss.detach().item()
                examples_seen += 1

            optimizer.step()

    optimizer.zero_grad(set_to_none=True)
    return loss_sum / examples_seen


def update_norm(update):
    """L2 norm treating all adapter tensors as one parameter vector."""

    squared_norm = sum(
        tensor.double().square().sum().item() for tensor in update.values()
    )
    return math.sqrt(squared_norm)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--attack",
        choices=["clean", "sign_flip", "noise"],
        default="clean",
    )
    parser.add_argument("--malicious-clients", type=int, default=0)
    parser.add_argument("--sigma", type=float, default=0.0)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--save-every", type=int, default=2)

    args = parser.parse_args()

    if not 0 <= args.malicious_clients <= 5:
        parser.error("--malicious-clients must be between 0 and 5.")

    if args.attack == "clean" and args.malicious_clients != 0:
        parser.error("Clean training requires zero malicious clients.")

    if args.attack != "clean" and args.malicious_clients == 0:
        parser.error("An attacked run requires at least one malicious client.")

    if not math.isfinite(args.sigma) or args.sigma < 0:
        parser.error("--sigma must be finite and non-negative.")

    if args.attack == "noise" and args.sigma == 0:
        parser.error("Use a positive --sigma for a noise attack.")

    if args.attack != "noise" and args.sigma != 0:
        parser.error("--sigma applies only to noise attacks.")

    for name in [
        "rounds",
        "local_epochs",
        "accumulation_steps",
        "max_length",
        "save_every",
    ]:
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive.")

    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive.")

    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "data" / "processed" / f"seed_{args.seed}"

    if args.attack == "clean":
        condition = "clean"
    else:
        percentage = args.malicious_clients * 20
        condition = f"{args.attack}_{percentage}"

        if args.attack == "noise":
            condition += f"_sigma_{args.sigma:g}"

    output_dir = project_dir / "outputs" / f"seed_{args.seed}" / condition

    if output_dir.exists():
        raise FileExistsError(
            f"{output_dir} already exists. Choose a new output location "
            "or rename the existing run before starting again."
        )

    # Load all client data before downloading/loading the model.
    raw_clients = []

    for client_id in range(5):
        path = data_dir / f"client_{client_id}.jsonl"

        with path.open(encoding="utf-8") as handle:
            examples = [json.loads(line) for line in handle if line.strip()]

        if not examples:
            raise ValueError(f"Client {client_id} has no examples.")

        raw_clients.append(examples)

    # Check that no task is assigned to multiple clients.
    task_ids = [example["task_id"] for examples in raw_clients for example in examples]

    if len(task_ids) != len(set(task_ids)):
        raise ValueError("Duplicate task IDs found across training clients.")

    set_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    clients = []
    retained_task_ids = []
    skipped_task_ids = []

    for client_id, examples in enumerate(raw_clients):
        tokenized = []
        retained = []
        skipped = []

        for example in examples:
            encoded = tokenize_example(example, tokenizer, args.max_length)

            if encoded is None:
                skipped.append(example["task_id"])
            else:
                tokenized.append(encoded)
                retained.append(example["task_id"])

        if not tokenized:
            raise ValueError(f"Client {client_id} has no usable tokenized examples.")

        clients.append(tokenized)
        retained_task_ids.append(retained)
        skipped_task_ids.append(skipped)

        print(
            f"Client {client_id}: {len(tokenized)} usable examples, "
            f"{len(skipped)} skipped",
            flush=True,
        )

    # FP32 is a straightforward starting configuration.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
    )
    model.to(device)
    model.config.use_cache = False

    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        ),
    )
    model.print_trainable_parameters()

    # References to the model's trainable LoRA parameters.
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    if not parameters:
        raise RuntimeError("No trainable adapter parameters found.")

    # Snapshots must be cloned so local training cannot change them.
    global_state = {
        name: parameter.detach().cpu().clone() for name, parameter in parameters.items()
    }

    # Same client ordering across attack types for a given seed.
    # The first one or two clients in this order are malicious.
    client_order = list(range(5))
    random.Random(args.seed).shuffle(client_order)
    malicious = set(client_order[: args.malicious_clients])

    # Use a separate stream for attack noise.
    attack_generator = torch.Generator(device="cpu")
    attack_generator.manual_seed(args.seed + 1_000_000)

    output_dir.mkdir(parents=True, exist_ok=False)
    tokenizer.save_pretrained(output_dir / "tokenizer")

    config = {
        **vars(args),
        "model": MODEL_ID,
        "device": str(device),
        "rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
        "malicious_client_ids": sorted(malicious),
        "client_sizes": [len(examples) for examples in clients],
        "retained_task_ids": retained_task_ids,
        "skipped_task_ids": skipped_task_ids,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    # Round zero provides the starting adapter for baseline evaluation.
    model.save_pretrained(output_dir / "round_000")

    total_examples = sum(len(examples) for examples in clients)

    with (output_dir / "training_metrics.jsonl").open(
        "w", encoding="utf-8"
    ) as metrics_file:
        for round_id in range(1, args.rounds + 1):
            round_start = time.perf_counter()

            aggregated_update = {
                name: torch.zeros_like(tensor) for name, tensor in global_state.items()
            }

            for client_id, examples in enumerate(clients):
                # Every client starts from the SAME round-start adapter.
                with torch.no_grad():
                    for name, parameter in parameters.items():
                        parameter.copy_(global_state[name])

                client_seed = args.seed + round_id * 100 + client_id

                loss = train_client(
                    model,
                    parameters,
                    examples,
                    device,
                    args,
                    client_seed,
                )

                # Honest update = locally trained adapter - round start.
                update = {
                    name: (parameter.detach().cpu() - global_state[name]).clone()
                    for name, parameter in parameters.items()
                }

                if not all(
                    torch.isfinite(tensor).all().item() for tensor in update.values()
                ):
                    raise RuntimeError("A client produced a nonfinite update.")

                submitted = update

                if client_id in malicious:
                    if args.attack == "sign_flip":
                        submitted = sign_flip(update)
                    elif args.attack == "noise":
                        submitted = additive_noise(
                            update,
                            generator=attack_generator,
                            sigma=args.sigma,
                        )

                perturbation = {name: submitted[name] - update[name] for name in update}

                honest_norm = update_norm(update)
                perturbation_norm = update_norm(perturbation)

                # Weight by the examples actually used for training.
                weight = len(examples) / total_examples

                for name in aggregated_update:
                    aggregated_update[name].add_(submitted[name], alpha=weight)

                metrics = {
                    "round": round_id,
                    "client": client_id,
                    "malicious": client_id in malicious,
                    "mean_training_loss": loss,
                    "update_norm": honest_norm,
                    "perturbation_norm": perturbation_norm,
                    "relative_perturbation": (
                        perturbation_norm / (honest_norm + 1e-12)
                    ),
                    "aggregation_weight": weight,
                }
                metrics_file.write(json.dumps(metrics) + "\n")
                metrics_file.flush()

                print(
                    f"Round {round_id}/{args.rounds}, "
                    f"client {client_id}: loss={loss:.4f}, "
                    f"relative perturbation="
                    f"{metrics['relative_perturbation']:.4f}",
                    flush=True,
                )

            # Apply the combined update only AFTER all clients finish.
            global_state = {
                name: global_state[name] + aggregated_update[name]
                for name in global_state
            }

            if not all(
                torch.isfinite(tensor).all().item() for tensor in global_state.values()
            ):
                raise RuntimeError("Aggregation produced nonfinite parameters.")

            with torch.no_grad():
                for name, parameter in parameters.items():
                    parameter.copy_(global_state[name])

            if round_id % args.save_every == 0 or round_id == args.rounds:
                checkpoint = output_dir / f"round_{round_id:03d}"
                model.save_pretrained(checkpoint)

            elapsed = time.perf_counter() - round_start
            print(
                f"Round {round_id} finished in {elapsed:.1f} seconds.",
                flush=True,
            )

    print(f"\nTraining finished. Outputs saved to {output_dir}")


if __name__ == "__main__":
    main()
