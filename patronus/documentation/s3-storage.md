# S3 Storage: Datasets and Results

> NeMo RL has **no built-in S3 support**. Datasets and checkpoints use local filesystem paths. This document covers workarounds.

---

## Loading Datasets from S3

| Dataset type | Loader | S3-compatible? |
|-------------|--------|----------------|
| `ResponseDataset` (jsonl, parquet, csv) | HuggingFace `load_dataset()` | Potentially (via `fsspec`/`s3fs`, untested) |
| `OpenAIFormatDataset` (`use_preserving_dataset=false`) | HuggingFace `load_dataset("json")` | Potentially |
| `OpenAIFormatDataset` (`use_preserving_dataset=true`) | Python `open()` | **No** |
| `NemoGymDataset` | Python `open()` | **No** |

**Recommended:** Download before training:

```bash
aws s3 cp s3://my-bucket/data/train.jsonl /tmp/train.jsonl && \
uv run python examples/run_sft.py data.train.data_path=/tmp/train.jsonl
```

HuggingFace Hub datasets work natively: `data.train.data_path: nvidia/OpenMathReasoning`.

---

## Storing Checkpoints on S3

`CheckpointManager` uses local filesystem operations (`pathlib.Path`, `mkdir`, `os.rename`, `open`). `checkpoint_dir` must be a local path.

**Recommended:** Sync after training or use S3-mounted filesystem:

```bash
# After training
aws s3 sync results/sft/ s3://my-bucket/results/sft/

# Or mount S3 bucket (caveats: latency, eventual consistency)
mount-s3 my-bucket /mnt/s3-bucket
uv run python examples/run_sft.py checkpointing.checkpoint_dir=/mnt/s3-bucket/results/sft
```

---

## Logs

- **WandB**: Uploaded to cloud automatically (no S3 needed)
- **TensorBoard**: Local only — sync with `aws s3 sync logs/ s3://...`

---

## Summary

| What | S3 Support | Workaround |
|------|-----------|------------|
| Dataset loading (standard) | Untested `fsspec` path | `aws s3 cp` before training |
| Dataset loading (preserving) | No | `aws s3 cp` before training |
| HuggingFace Hub datasets | Yes (native) | None needed |
| Checkpoint saving | No | `aws s3 sync` or S3-mount |
| WandB logging | Yes (cloud) | None needed |
| TensorBoard logging | No | `aws s3 sync` or S3-mount |
