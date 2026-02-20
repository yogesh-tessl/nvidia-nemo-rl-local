# SFT (Supervised Fine-Tuning)

Supervised Fine-Tuning trains a pretrained language model to reproduce assistant responses using next-token prediction loss computed **only on assistant tokens**. System, user, and tool tokens are used as context but do not receive loss.

## Which doc should I read?

- **Getting started** → [SFT Examples](sft-examples.md) (commands you can copy-paste)
- **What parameters exist** → [SFT Parameters](sft-parameters.md) (complete catalogue)
- **How to format data** → [SFT Data Formats](sft-data-formats.md) (OpenAI chat, I/O pairs, tools)
- **How the pipeline works** → [SFT Pipeline](sft-pipeline.md) (architecture, data flow diagrams)
- **Something broke** → [SFT Troubleshooting](sft-troubleshooting.md) (OOM, logs, hardware)

## Quick Start

```bash
uv run examples/run_sft.py --config examples/configs/sft.yaml
```

## Key Concepts

- **Loss masking**: Only assistant tokens receive loss (`token_loss_mask=1`). System, user, and tool tokens are masked (`token_loss_mask=0`).
- **loss_multiplier**: Per-sample float. Set to `0.0` for samples exceeding `max_total_sequence_length` (masked out, not truncated).
- **sample_mask**: Batch-level mask combining loss_multiplier with token_loss_mask for final loss.

## Entry Points

| Script | Purpose |
|--------|---------|
| `examples/run_sft.py` | Standard SFT training |
| `examples/run_vlm_sft.py` | VLM SFT (thin wrapper: `sft_main(is_vlm=True)`) |

## Key Files

| File | Role |
|------|------|
| `nemo_rl/algorithms/sft.py` | SFTConfig, setup(), sft_train(), validate() |
| `nemo_rl/data/processors.py` | PROCESSOR_REGISTRY, sft_processor |
| `nemo_rl/data/llm_message_utils.py` | get_formatted_message_log(), add_loss_mask_to_message_log() |
| `nemo_rl/algorithms/loss_functions.py` | NLLLoss |
| `examples/configs/sft.yaml` | Base SFT config with all defaults |

## See Also

- [Framework Overview](../nemo/overview.md) -- how SFT fits into NeMo RL
- [GRPO Documentation](../grpo/README.md) -- reinforcement learning alternative
- [VLM Differences](../vlm/vlm-differences.md) -- VLM-specific changes for SFT and GRPO
