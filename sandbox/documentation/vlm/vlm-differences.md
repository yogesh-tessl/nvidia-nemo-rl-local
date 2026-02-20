# VLM vs LLM Differences

> **Summary:** VLM support adds multimodal (text + image) capabilities to SFT and GRPO. Key differences: `AutoProcessor` instead of `AutoTokenizer`, `vlm_hf_data_processor` for mixed content, `VLMEnvironment` with weighted rewards, and several config constraints (no sequence packing, lower LR).

**Related documents:**
- [Framework Overview](../nemo/overview.md)
- [SFT Documentation](../sft/README.md) -- SFT deep-dive
- [GRPO Documentation](../grpo/README.md) -- GRPO deep-dive

---

## Script Differences

### GRPO: `run_grpo.py` vs `run_vlm_grpo.py`

| Aspect | LLM | VLM |
|--------|-----|-----|
| Tokenizer | `AutoTokenizer` | `AutoProcessor` (includes image processor) |
| Data setup | `setup_response_data(tokenizer)` | `setup_response_data(processor, is_vlm=True)` |
| vLLM constraint | None | `skip_tokenizer_init` must be `False` |

### SFT: `run_sft.py` vs `run_vlm_sft.py`

VLM SFT is a 3-line wrapper: `sft_main(is_vlm=True)`. The `is_vlm` flag causes `get_tokenizer()` to return `AutoProcessor`.

---

## Data Processing

| Aspect | LLM Processors | `vlm_hf_data_processor` |
|--------|---------------|------------------------|
| Input | Text-only messages | Mixed text + image content |
| Message format | `{"role": "user", "content": "text"}` | `{"role": "user", "content": [{"type": "text", ...}, {"type": "image", ...}]}` |
| Tokenization | `tokenizer.apply_chat_template()` | `processor.apply_chat_template()` (handles images) |
| Multimodal data | None | `PackedTensor` for pixel_values, image_grid_thw |

The `vlm_hf_data_processor` resolves image references, processes through the image processor, and stores as `PackedTensor` objects (variable spatial dimensions concatenated with metadata for later unpacking).

---

## VLM Environment

`VLMEnvironment` uses weighted multi-reward functions:

| Function | Config Name | Purpose |
|----------|------------|---------|
| `format_reward` | `format` | Output format check (e.g., XML tags) |
| `exact_answer_alphanumeric_reward` | `exact_alnum` | Alphanumeric exact match |
| `math_expression_reward` | `math_expr` | Math equivalence |
| `bbox_giou_reward` | `bbox_giou` | Bounding box GIoU (accepts `giou_penalty_thres`) |

Pre-configured tasks: `clevr-cogent` (format+exact_alnum), `geometry3k` (format+math_expr), `refcoco` (format+bbox_giou).

---

## Config Differences: VLM vs LLM GRPO Defaults

| Parameter | LLM | VLM | Why |
|-----------|-----|-----|-----|
| `model_name` | `Qwen/Qwen2.5-1.5B` | `Qwen/Qwen2.5-VL-3B-Instruct` | Vision encoder |
| `optimizer.lr` | 5e-6 | 5e-7 | VLMs more sensitive (10x lower) |
| `max_total_sequence_length` | 512 | 2048 | Images consume many tokens |
| `dynamic_batching.enabled` | false | true | VLM sequences vary due to images |
| `sequence_packing.enabled` | true | false | Incompatible with multimodal |
| `num_prompts_per_step` | 32 | 8 | Higher per-sample memory |
| `gpus_per_node` | 1 | 2 | More GPU memory needed |
| `train_global_batch_size` | 512 | 128 | Memory constraints |
| `skip_tokenizer_init` | (not set) | false | **Required** for image processing |

---

## Running VLM Training

```bash
# VLM GRPO
uv run examples/run_vlm_grpo.py --config examples/configs/vlm_grpo_3B.yaml

# VLM SFT
uv run examples/run_vlm_sft.py --config <path-to-vlm-sft-config.yaml>
```

### Adding a New VLM Task

1. Register dataset in `DATASET_REGISTRY` with multimodal `format_data()`
2. Add reward functions to `nemo_rl/environments/rewards.py` if needed
3. Add environment config under `env:` with reward function weights
4. Update `vlm_hf_data_processor` if the task has a unique format
