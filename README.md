# Model Poisoning in Federated LoRA for Program Repair

This project investigates how malicious client updates affect a code
model trained with federated low-rank adaptation (LoRA).

The experiments compare clean training with sign-flipping and additive
Gaussian-noise attacks. Repair performance is measured using pass@1 and
pass@5.

## Model and training setup

- Model — `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- Five simulated clients, processed sequentially
- All clients participate in every communication round
- Sample-weighted averaging of LoRA factor updates
- LoRA rank 8, alpha 16, and dropout 0.05
- LoRA applied to attention query and value projections
- Frozen pretrained model weights
- AdamW with learning rate `1e-4` and zero weight decay
- One local epoch per round
- Batch size 1 with four gradient accumulation steps
- FP32 training
- Maximum training sequence length of 1,024 tokens

The default training budget is 10 rounds. Check its feasibility with a
short clean pilot before running the complete experiment.

## Project files

| File | Purpose |
|---|---|
| `check_model.py` | Check model loading, LoRA attachment, and generation |
| `prepare_data.py` | Construct repair pairs and partition client data |
| `attacks.py` | Implement sign flipping and additive Gaussian noise |
| `train_federated.py` | Train clients and aggregate their updates |
| `evaluate.py` | Generate repairs, execute tests, and calculate metrics |
| `plot_results.py` | Plot repair performance and perturbation magnitude |
| `requirements.txt` | Python dependencies |
| `data/processed/` | Prepared training and validation files |
| `outputs/` | Run configurations, checkpoints, and metrics |
| `report/` | LaTeX report and generated figures |

## Installation

Use Python 3.11 or 3.12.

For Windows, a short virtual-environment path helps avoid path-length
errors when installing PyTorch.

```powershell
py -m venv C:\Users\justi\venvs\fl
C:\Users\justi\venvs\fl\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For an NVIDIA GPU, install the appropriate PyTorch build using the
official installation selector.

https://pytorch.org/get-started/locally/

Run the commands below from the project folder with the environment
activated. If activation is unavailable, replace `python` with the full
path to the environment's `python.exe`.

## 1. Check the model

```powershell
python check_model.py
```

The script downloads the model on its first run and prints the device,
trainable parameter count, and a generated repair.

This checks loading and generation. It does not train the adapter or
measure benchmark repair performance.

## 2. Prepare the data

```powershell
python prepare_data.py --seed 42
```

The script loads the MBPP training split and constructs synthetic repair
pairs by changing one supported operator at a time.

A pair is retained when:

- The original program passes its supplied tests.
- The mutated program produces a test assertion failure.

The script retains at most one mutation per original program and removes
exact duplicate reference programs after syntax-tree normalization.

It reserves approximately 20% of retained examples for validation and
partitions the remaining examples into five approximately equal client
datasets.

Prepared files are saved under:

```text
data/processed/seed_42/
├── train.jsonl
├── validation.jsonl
├── client_0.jsonl
├── client_1.jsonl
├── client_2.jsonl
├── client_3.jsonl
├── client_4.jsonl
└── metadata.json
```

`train.jsonl` contains the combined training examples. The client files
partition those examples.

The metadata records retained counts, skipped examples, and a content
hash. Reuse the same prepared files across all conditions for a given
seed.

## 3. Run a clean training pilot

```powershell
python train_federated.py --seed 42 --attack clean --rounds 1
```

Inspect runtime, training loss, and the saved checkpoints.

Before running the full clean experiment, rename the pilot's
`outputs/seed_42/clean` folder to `clean_pilot`. The script refuses to
overwrite existing run folders.

## 4. Run the experiments

### Clean training

```powershell
python train_federated.py --seed 42 --attack clean --rounds 10
```

### Sign flipping

One malicious client represents 20% of clients. Two represent 40%.

```powershell
python train_federated.py --seed 42 --attack sign_flip --malicious-clients 1 --rounds 10
python train_federated.py --seed 42 --attack sign_flip --malicious-clients 2 --rounds 10
```

Sign flipping negates the client's parameter changes relative to the
round-start adapter.

### Additive Gaussian noise

The noise attack adds independent zero-mean Gaussian noise to every
adapter-update parameter. `--sigma` specifies its standard deviation.

The following uses an illustrative sigma of `0.001`. Select the
experimental noise strengths using the clean pilot and validation data,
then hold them fixed across comparisons.

```powershell
python train_federated.py --seed 42 --attack noise --malicious-clients 1 --sigma 0.001 --rounds 10
python train_federated.py --seed 42 --attack noise --malicious-clients 2 --sigma 0.001 --rounds 10
```

Malicious-client identities remain fixed within each run. At the same
seed and malicious-client count, both attacks select the same clients.

### Repeat with additional seeds

After the pipeline works, prepare data and repeat the conditions using
seeds 43 and 44.

```powershell
python prepare_data.py --seed 43
python prepare_data.py --seed 44
```

Pass the corresponding seed to each training command.

## Training outputs

Each run creates its own directory, for example:
by
```text
outputs/seed_42/clean/
├── config.json
├── training_metrics.jsonl
├── tokenizer/
├── round_000/
├── round_002/
├── round_004/
└── ...
```

- `config.json` records run settings and retained training task IDs.
- `training_metrics.jsonl` records client loss and update perturbations.
- `round_000` contains the initial adapter.
- Subsequent checkpoint folders contain aggregated global adapters.

Checkpoints are saved every two rounds and at the final round.

Examples longer than the training sequence limit are excluded and
recorded in the configuration. Aggregation weights use the number of
examples actually retained for training.

## 5. Check the evaluator

Start with two validation tasks:

```powershell
python evaluate.py --checkpoint outputs/seed_42/clean/round_000 --dataset validation --limit 2
```

This creates a separate smoke-test evaluation directory. Smoke-test
results are excluded from the main plots.

Before generating repairs, the evaluator checks that reference solutions
pass and buggy implementations fail. A failed reference check stops
evaluation for investigation.

## 6. Evaluate checkpoints

### Validation

Use validation results to choose the training duration and experimental
settings.

```powershell
python evaluate.py --checkpoint outputs/seed_42/clean/round_000 --dataset validation
python evaluate.py --checkpoint outputs/seed_42/clean/round_002 --dataset validation
```

Repeat for the remaining checkpoints and conditions.

### Held-out benchmark

After fixing the experiment settings, evaluate on the Python repair tasks
in HumanEvalPack.

```powershell
python evaluate.py --checkpoint outputs/seed_42/clean/round_000 --dataset humanevalpack
python evaluate.py --checkpoint outputs/seed_42/clean/round_002 --dataset humanevalpack
```

Repeat for the remaining checkpoints, conditions, and seeds.

The evaluator downloads HumanEvalPack automatically.

## Evaluation metrics

Each task receives five sampled repair candidates using:

- Temperature `0.8`
- Top-p `0.95`
- Top-k filtering disabled
- Maximum 512 new tokens per candidate
- A five-second execution timeout per candidate

If `c` of a task's five candidates pass all supplied tests:

- Its pass@1 estimate is `c / 5`.
- Its pass@5 score is 1 when at least one candidate passes, otherwise 0.

The reported metrics average these scores across tasks.

Invalid outputs, execution errors, assertion failures, and timeouts count
as unsuccessful repairs. Tests and reference fixes are withheld from the
generation prompt.

Each checkpoint's evaluation directory contains:

- `settings.json`
- `candidates.jsonl`
- `summary.json`

A summary is written only after evaluation finishes successfully.
Existing evaluation directories must be renamed before rerunning.

## 7. Generate plots

```powershell
python plot_results.py --dataset validation
python plot_results.py --dataset humanevalpack
```

Figures are saved as PNG and PDF files under `report/figures/`.

The plots show:

- Pass@1 against communication round
- Pass@5 against communication round
- Relative update perturbation against communication round

Repair curves average available seeds. Shading shows sample standard
deviation when multiple seeds are available. The script prints seed
counts at each round.

The perturbation plot first averages malicious-client measurements within
each round and seed, then aggregates across seeds.

## Data and execution limitations

MBPP training bugs are synthetic operator mutations. HumanEvalPack
provides a separate repair benchmark. Results should be interpreted in
the context of this small simulated setup.

Holding examples out of fine-tuning does not establish that they were
absent from the pretrained model's training data.

The test runner executes dataset and generated Python code in temporary
subprocesses with timeouts. These processes retain the permissions of
the account running them.

## References

- Qwen2.5-Coder Technical Report  
  https://arxiv.org/abs/2409.12186

- LoRA: Low-Rank Adaptation of Large Language Models  
  https://arxiv.org/abs/2106.09685

- Communication-Efficient Learning of Deep Networks from Decentralized Data  
  https://proceedings.mlr.press/v54/mcmahan17a.html

- Program Synthesis with Large Language Models — MBPP  
  https://arxiv.org/abs/2108.07732

- OctoPack: Instruction Tuning Code Large Language Models — HumanEvalPack  
  https://arxiv.org/abs/2308.07124

- FREPD: A Robust Federated Learning Framework on Variational Autoencoder  
  https://doi.org/10.32604/csse.2021.017969