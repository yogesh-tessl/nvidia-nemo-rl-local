# Bug: `concatenate_datasets` incompatible with `PreservingDataset`

## Summary

`examples/run_sft.py` uses HuggingFace's `concatenate_datasets()` to merge train/validation datasets, but this function only accepts HF `Dataset` or `IterableDataset` objects. When `use_preserving_dataset: true` is set in the data config, `load_response_dataset()` returns an `OpenAIFormatDataset` whose `.dataset` attribute is a `PreservingDataset` (not an HF `Dataset`), causing `concatenate_datasets()` to raise a `ValueError`.

## Error

```
ValueError: Expected a list of Dataset objects or a list of IterableDataset objects,
but element at position 0 is a PreservingDataset.
```

## Affected code

`examples/run_sft.py` — `setup_data()` function, two locations:

1. **Train dataset concatenation** (line ~89):
   ```python
   merged_data = concatenate_datasets([data.dataset for data in data_list])
   ```

2. **Validation dataset concatenation** (line ~136):
   ```python
   merged_val_data = concatenate_datasets(val_data_list)
   ```

## Root cause

`PreservingDataset` (`nemo_rl/data/datasets/response_datasets/oai_format_dataset.py`) is a custom dataset class that preserves heterogeneous dictionary structures without None-filling — necessary for tool-call data where samples have different argument schemas. It implements `__len__`, `__getitem__`, `__iter__`, and `map()`, but is not a subclass of HF `Dataset`, so `concatenate_datasets()` rejects it.

The `use_preserving_dataset` config option was added to `OpenAIFormatDataset` but the downstream concatenation in `run_sft.py` was never updated to handle it.

## Fix

Check whether any dataset in the list is a `PreservingDataset` and concatenate by flattening the underlying `.data` lists instead of using `concatenate_datasets()`:

```python
from nemo_rl.data.datasets.response_datasets.oai_format_dataset import PreservingDataset

# Replace:
merged_data = concatenate_datasets([data.dataset for data in data_list])

# With:
train_datasets = [data.dataset for data in data_list]
if any(isinstance(d, PreservingDataset) for d in train_datasets):
    merged_data = PreservingDataset([item for d in train_datasets for item in d])
else:
    merged_data = concatenate_datasets(train_datasets)
```

Same pattern for validation concatenation.

## Reproducer

Any SFT config with `use_preserving_dataset: true` in the data section triggers this. Example:

```bash
uv run python examples/run_sft.py \
    --config patronus/examples/configs/sft_lora_example.yaml
```

## Status

Fixed in `patronus/scripts/algorithms/run_sft.py`. The upstream `examples/run_sft.py` still has this bug.