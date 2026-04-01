# NeMo RL Framework Overview

NeMo RL is NVIDIA's open-source post-training library for multimodal models (LLMs, VLMs). It supports algorithms including GRPO, DAPO, SFT, DPO, Reward Modeling, and On-policy Distillation, scaling from 1 GPU to thousands. The framework uses **Ray** for distributed orchestration and **uv** as the package manager.

---

## Core Terminology

| Term | Definition | Code Reference |
|------|-----------|----------------|
| Policy | The language model + optimizer wrapped in a `Policy` class that bridges training and generation backends | `nemo_rl/models/policy/lm_policy.py` |
| BatchedDataDict | Core distributed data container; a dict of tensors with a `.size` property and `.scatter()`/`.gather()` for distribution across workers | `nemo_rl/distributed/batched_data_dict.py` |
| DatumSpec | TypedDict holding one training example: `{message_log, length, extra_env_info, loss_multiplier, idx}` | `nemo_rl/data/interfaces.py` |
| LLMMessageLogType | `list[dict]` where each dict has `{role, content, token_ids}` per conversation turn | `nemo_rl/data/interfaces.py` |
| loss_multiplier | Per-sample float (0.0 or 1.0); 0.0 masks out samples exceeding max_seq_length | `nemo_rl/data/processors.py` |
| token_loss_mask | Per-token binary mask; 1 for assistant tokens, 0 for system/user/tool tokens | `nemo_rl/data/llm_message_utils.py` |
| sample_mask | Batch-level mask = loss_multiplier values; combines with token_loss_mask for final loss | `nemo_rl/algorithms/sft.py` |
| Rollout | In GRPO: generating multiple responses per prompt, scoring them with environments, computing advantages | `nemo_rl/experience/rollouts.py` |
| Environment | Object that accepts state/action history and returns rewards (MathEnvironment, VLMEnvironment, etc.) | `nemo_rl/environments/interfaces.py` |
| TaskDataSpec | Per-task configuration holding system prompt and prompt file paths | `nemo_rl/data/interfaces.py` |
| Rank | Unique integer ID (0 to world_size-1) assigned to each GPU worker; determines data partition and collective communication role | `nemo_rl/distributed/worker_groups.py` |
| World size | Total number of GPU workers across all nodes; equals `gpus_per_node * num_nodes` | `nemo_rl/distributed/virtual_cluster.py` |
| Bundle | Ray resource unit = 1 GPU + N CPUs; the smallest schedulable unit in a placement group | `nemo_rl/distributed/virtual_cluster.py` |
| Placement group | Ray abstraction grouping bundles for co-scheduling; ensures workers land on the same or related nodes | `nemo_rl/distributed/virtual_cluster.py` |
| Colocation | Sharing physical GPUs between training and generation; one sleeps while the other runs | `nemo_rl/models/generation/vllm/vllm_generation.py` |
| Weight refitting | Transferring updated weights from training backend to generation backend after each training step | `nemo_rl/models/policy/lm_policy.py` |
| NamedSharding | N-dimensional rank layout with named axes (DP, TP, PP, CP); controls data distribution and result collection | `nemo_rl/distributed/named_sharding.py` |

---

## Architecture Overview

| Directory | Responsibility |
|-----------|---------------|
| `nemo_rl/algorithms/` | Training algorithms: `sft.py`, `grpo.py`, `dpo.py`, `rm.py`, `distillation.py`, `loss_functions.py` |
| `nemo_rl/models/policy/` | `lm_policy.py` (Policy class), `interfaces.py` (PolicyInterface) |
| `nemo_rl/models/dtensor/` | DTensor/FSDP2 training backend |
| `nemo_rl/models/megatron/` | Megatron Core training backend |
| `nemo_rl/models/generation/` | vLLM (`vllm/`), SGLang (`sglang/`) generation backends |
| `nemo_rl/distributed/` | Ray infrastructure, `batched_data_dict.py`, `worker_groups.py`, `virtual_cluster.py` |
| `nemo_rl/data/` | Data loading, `processors.py` (PROCESSOR_REGISTRY), `llm_message_utils.py`, `collate_fn.py`, `multimodal_utils.py` |
| `nemo_rl/environments/` | RL environments: math, math_multi_reward, code, code_jaccard, VLM, reward model, NeMo Gym; `games/` subdir for sliding puzzle |
| `nemo_rl/experience/` | `rollouts.py` -- rollout generation and experience management |
| `nemo_rl/utils/` | `logger.py`, `checkpoint.py`, `config.py`, `timer.py` |

---

## Infrastructure and Tools

- **Ray** -- Distributed orchestration: `RayVirtualCluster` manages GPU placement groups, Ray remote actors run workers across nodes. See [Distributed Infrastructure](distributed-infrastructure.md).
- **vLLM** -- Primary inference/generation backend for rollout generation in GRPO. See [Generation Backends](generation-backends.md).
- **SGLang** -- Experimental alternative generation backend (conflicts with fsdp/automodel/mcore/vllm extras). See [Generation Backends](generation-backends.md).
- **FSDP2/DTensor** -- Default training backend using PyTorch-native parallelization. See [DTensor Backend](dtensor-backend.md).
- **Megatron Core** -- Advanced training backend with 6D parallelism support. See [Megatron Backend](megatron-backend.md).
- **NCCL** -- GPU-to-GPU communication for weight transfer between training and generation workers. See [Distributed Infrastructure](distributed-infrastructure.md).

---

## Training Backends

NeMo RL supports two training backends. Only one can be active at a time.

| Feature | DTensor (FSDP2) | Megatron Core |
|---------|----------------|---------------|
| Config key | `policy.dtensor_cfg` | `policy.megatron_cfg` |
| Default | Yes (`_v2: true`, `enabled: true`) | No (`enabled: false`) |
| Parallelism | FSDP2 + TP + SP + CP | 6D parallelism (TP, PP, CP, EP, SP, DP) |
| LoRA | `lora_cfg` section, Triton kernels | `peft` section, A2A experimental |
| Optimizer | PyTorch `torch.optim.AdamW` | Megatron distributed optimizer |
| FP8 | Not supported | Supported via `fp8_cfg` |
| MoE | Not supported | Full support (token dispatch, deep EP, etc.) |
| Best for | Quick experiments, small models, LoRA | Large-scale training, PP, FP8, MoE |

Both backends are orchestrated through the `Policy` class (`nemo_rl/models/policy/lm_policy.py`), which creates a `RayWorkerGroup` of backend-specific workers. The `Policy` class handles data sharding via `NamedSharding`, dispatches work to workers, and aggregates results.

For deep-dives:
- [DTensor Backend](dtensor-backend.md) -- FSDP2 sharding, TP plans, LoRA V2, weight refitting
- [Megatron Backend](megatron-backend.md) -- 6D parallelism, HF-to-Megatron conversion, FP8, MoE, distributed optimizer

---

## Generation Backends

Generation backends handle inference during GRPO rollouts, evaluation, and text generation.

| Backend | Config | Deployment | Weight Transfer |
|---------|--------|-----------|----------------|
| **vLLM** (primary) | `policy.generation.backend: "vllm"` | Colocated (share GPUs) or dedicated (separate GPUs) | IPC/ZMQ (colocated) or NCCL broadcast (dedicated) |
| **SGLang** (experimental) | `policy.generation.backend: "sglang"` | Dedicated only | HTTP API |

Colocated mode (default) shares training GPUs -- the training backend "sleeps" while vLLM generates, then "wakes" to train. Dedicated mode uses separate GPU pools and can overlap training and generation.

For details: [Generation Backends](generation-backends.md)

---

## Configuration System

### YAML Inheritance

Configs use a `defaults` key to inherit from parent configs. Child values override parent values via deep merge. Use `_override_: true` to completely replace a section instead of merging.

```
examples/configs/sft.yaml  (base defaults)
  |
  +--> examples/configs/recipes/llm/sft-llama3.2-1b-*.yaml  (model, dataset, cluster overrides)
  +--> examples/configs/sft_openmathinstruct2.yaml  (model and data overrides)
```

### CLI Overrides

After YAML loading, Hydra-style overrides from the command line are applied:

```bash
uv run examples/run_sft.py \
    --config examples/configs/sft.yaml \
    sft.max_num_epochs=5 \
    policy.optimizer.kwargs.lr=1e-5
```

**Constraint**: CLI overrides can only modify keys that already exist in the resolved config (struct mode).

### Variable Interpolation

Configs use `${path.to.value}` references:
- `${policy.model_name}` -- reference another config value
- `${mul:${a}, ${b}}` -- custom resolver (multiply)
- `${max:${a}, ${b}}` -- custom resolver (maximum)

---

## Data Pipeline

High-level data flow from config to training:

```
YAML config
  --> DATASET_REGISTRY lookup --> Dataset class --> set_processor() from PROCESSOR_REGISTRY
  --> AllTaskProcessedDataset(dataset, tokenizer, processors, max_seq_length)
  --> __getitem__() --> processor(datum) --> DatumSpec{message_log, length, loss_multiplier}
  --> StatefulDataLoader(collate_fn=rl_collate_fn) --> BatchedDataDict
  --> add_loss_mask_to_message_log() --> batched_message_log_to_flat_message()
  --> BatchedDataDict{input_ids, input_lengths, token_mask, sample_mask}
  --> Policy.train(data, loss_fn)
```

For detailed data pipeline diagrams, see [SFT Pipeline Architecture](../sft/sft-pipeline.md).

---

## How Algorithms Differ

| Aspect | SFT | GRPO | DPO | RM |
|--------|-----|------|-----|-----|
| Loss function | NLLLoss (next-token) | ClippedPGLossFn (PPO-style clipped ratio) | DPOLossFn | NLLLoss variant |
| Generation needed? | No | Yes (vLLM rollouts) | No | No |
| Reference model? | No | Yes (KL penalty) | Yes | No |
| Environment? | No | Yes (MathEnv, CodeEnv, VLMEnv, etc.) | No | No |
| Data flow | messages --> loss on assistant tokens | prompts --> generate --> score --> advantage --> policy gradient | chosen/rejected pairs --> preference loss | context + completions --> ranking loss |
| Entry point | `run_sft.py` | `run_grpo.py` | `run_dpo.py` | `run_rm.py` |

---

## Entry Points

All entry point scripts are located in `examples/`:

| Script | Algorithm | Default Config |
|--------|-----------|---------------|
| `run_sft.py` | Supervised Fine-Tuning | `examples/configs/sft.yaml` |
| `run_grpo.py` | Group Relative Policy Optimization | `examples/configs/grpo_math_1B.yaml` |
| `run_dpo.py` | Direct Preference Optimization | `examples/configs/dpo.yaml` |
| `run_rm.py` | Reward Modeling | `examples/configs/rm.yaml` |
| `run_distillation.py` | On-policy Distillation | `examples/configs/distillation.yaml` |
| `run_eval.py` | Evaluation | `examples/configs/eval.yaml` |
| `run_vlm_grpo.py` | VLM GRPO | `examples/configs/vlm_grpo_3B.yaml` |
| `run_vlm_sft.py` | VLM SFT | (uses `run_sft.py` with `is_vlm=True`) |
| `run_grpo_sliding_puzzle.py` | Game GRPO (multi-turn sliding puzzle) | `examples/configs/grpo_sliding_puzzle.yaml` |

For deep-dives into individual algorithms:
- [SFT Documentation](../sft/README.md)
- [GRPO Documentation](../grpo/README.md)
- [VLM Differences](../vlm/vlm-differences.md)

For backend and infrastructure deep-dives:
- [DTensor Backend](dtensor-backend.md)
- [Megatron Backend](megatron-backend.md)
- [Generation Backends](generation-backends.md)
- [Distributed Infrastructure](distributed-infrastructure.md)
