# NeMo RL SFT Pipeline: Architecture and Data Flow

> **Summary:** SFT fine-tunes a pretrained LM on supervised data, computing next-token prediction loss only on assistant tokens. This document traces the full path from CLI to checkpoint, including data flow diagrams and component relationships.

Entry point: `examples/run_sft.py` | Algorithm: `nemo_rl/algorithms/sft.py` | Base config: `examples/configs/sft.yaml`

**Related documents:**
- [SFT Parameters](sft-parameters.md) -- complete parameter catalogue
- [SFT Data Formats](sft-data-formats.md) -- input data format requirements
- [SFT Examples](sft-examples.md) -- running examples and LoRA
- [SFT Troubleshooting](sft-troubleshooting.md) -- OOM debugging, logs, hardware

---

## End-to-End Pipeline Flow

```mermaid
flowchart TD
    A["CLI: uv run python examples/run_sft.py\n--config path/to/config.yaml\nkey=value overrides"] --> B

    B["Config Loading\n(load_config → parse_hydra_overrides → resolve)"]
    B --> C["Ray Init + Tokenizer"]
    C --> E["Data Setup\n(DATASET_REGISTRY → AllTaskProcessedDataset)"]
    E --> F["SFT Setup\n(Logger, CheckpointManager, DataLoader,\nRayVirtualCluster, Policy, NLLLoss)"]
    F --> G["Training Loop"]
    G --> G1["Per-step: batch → loss mask → Policy.train()"]
    G1 --> G4{"Validate?\nstep % val_period == 0"}
    G4 -- Yes --> G5["validate() → avg val_loss"]
    G4 -- No --> G6{"Checkpoint?\nstep % save_period == 0"}
    G5 --> G6
    G6 -- Yes --> G7["CheckpointManager.save()"]
    G6 -- No --> G8["Log metrics"]
    G7 --> G8 --> G1
```

---

## Per-Step Data Processing

```mermaid
sequenceDiagram
    participant DL as StatefulDataLoader
    participant PROC as sft_processor
    participant MASK as add_loss_mask_to_message_log
    participant FLAT as batched_message_log_to_flat_message
    participant POL as Policy
    participant LOSS as NLLLoss

    DL->>PROC: __getitem__(idx)
    Note over PROC: apply_chat_template turn-by-turn<br/>tokenize → add BOS/EOS → DatumSpec

    PROC->>MASK: batch["message_log"]
    Note over MASK: assistant → mask=1, others → mask=0

    MASK->>FLAT: concatenate turns, pad to max length
    FLAT->>POL: {input_ids, input_lengths, token_mask, sample_mask}
    POL->>LOSS: logits, data
    Note over LOSS: loss = -masked_mean(log_probs, mask)<br/>normalized by global_valid_tokens
    LOSS-->>POL: loss + metrics → backward + optimizer.step()
```

---

## Component Relationships

```mermaid
classDiagram
    class MasterConfig {
        policy, data, sft, logger,
        cluster, checkpointing
    }
    class AllTaskProcessedDataset {
        +__getitem__(idx) → DatumSpec
    }
    class DatumSpec {
        message_log, length,
        loss_multiplier, idx
    }
    class Policy {
        +train(data, loss_fn)
    }
    class NLLLoss {
        +__call__(logits, data) → loss
    }

    MasterConfig --> AllTaskProcessedDataset
    AllTaskProcessedDataset --> DatumSpec
    Policy --> NLLLoss
```

Datasets are loaded via `DATASET_REGISTRY` (e.g., `openai_format` → `OpenAIFormatDataset`), bound to a processor from `PROCESSOR_REGISTRY` (e.g., `sft_processor`), merged via `concatenate_datasets()`, and wrapped in `AllTaskProcessedDataset`.

---

## Configuration System

### YAML Inheritance

Configs use `defaults` key for inheritance (deep merge). Use `_override_: true` to replace a section entirely.

```mermaid
flowchart LR
    BASE["sft.yaml"] --> RECIPE["recipes/llm/sft-llama3.2-1b-...yaml"]
    BASE --> CUSTOM["sft_openmathinstruct2.yaml"]
```

### CLI Overrides

Hydra-style, struct mode (only existing keys): `sft.max_num_epochs=5 policy.optimizer.kwargs.lr=1e-5`

### Variable Interpolation

`${policy.model_name}`, `${mul:${a}, ${b}}`, `${max:${a}, ${b}}`

---

## Data Pipeline Detail

```
YAML data.train config → DATASET_REGISTRY lookup → load data → set_processor()
  → concatenate_datasets() → AllTaskProcessedDataset(tokenizer)
```

### Processor Pipeline (sft_processor)

```
Raw {messages, tools?} → get_formatted_message_log(tokenizer, tools=tools)
  → turn-by-turn tokenization, BOS/EOS → DatumSpec {message_log, length, loss_multiplier}
  → If length > max_seq_length: loss_multiplier = 0.0
```

### Loss Masking

Only assistant tokens receive loss:
```
System/User/Tool: token_loss_mask = 0  (masked)
Assistant:        token_loss_mask = 1  (trained)
```

Implemented by `add_loss_mask_to_message_log(batch, roles_to_train_on=["assistant"])`.

---

## Key Files Reference

| Concept | File |
|---------|------|
| Entry point | `examples/run_sft.py` |
| SFT algorithm | `nemo_rl/algorithms/sft.py` |
| Config loading | `nemo_rl/utils/config.py` |
| Dataset registry | `nemo_rl/data/datasets/response_datasets/__init__.py` |
| OpenAI format loader | `nemo_rl/data/datasets/response_datasets/oai_format_dataset.py` |
| Data processors | `nemo_rl/data/processors.py` |
| Message formatting | `nemo_rl/data/llm_message_utils.py` |
| Loss function | `nemo_rl/algorithms/loss_functions.py` |
| Policy | `nemo_rl/models/policy/lm_policy.py` |
| Checkpointing | `nemo_rl/utils/checkpoint.py` |

---

## WandB Integration

| Metric | Description |
|--------|-------------|
| `train/loss` | NLL loss on assistant tokens |
| `train/grad_norm` | Gradient norm |
| `train/valid_tokens_per_sec_per_gpu` | Throughput |
| `validation/val_loss` | Validation NLL loss |
| `timing/train/*` | Step timing breakdown |
| `ray/*` | GPU utilization and memory (if `monitor_gpus: true`) |

The `Logger` multi-backend multiplexer creates `WandbLogger` which uploads source files as artifacts, captures git diffs, and logs GPU metrics via Ray Prometheus scraping.
