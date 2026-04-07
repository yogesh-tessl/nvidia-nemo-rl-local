# Setup Log

## 2026-04-06: Car Sales Dialog Environment Preparation

### What was done

1. **Initialized Gym submodule**
   ```bash
   git submodule update --init 3rdparty/Gym-workspace/Gym
   ```
   Checked out commit `23cdeb38077d7b72a5fbae0927a2e1a74bfc15f7`.

2. **Copied overlay files into Gym**
   ```bash
   NEMO_GYM=3rdparty/Gym-workspace/Gym
   DEPS=patronus/scripts/dependencies
   cp -r "$DEPS/resources_servers/patronus_dialog"          "$NEMO_GYM/resources_servers/"
   cp -r "$DEPS/responses_api_agents/patronus_dialog_agent" "$NEMO_GYM/responses_api_agents/"
   cp -r "$DEPS/patronus-nemo-gym-integrations"             "$NEMO_GYM/"
   ```

3. **Created combined car sales dataset**
   ```bash
   cat $NEMO_GYM/resources_servers/patronus_dialog/data/car_sales_*.jsonl > \
       $NEMO_GYM/resources_servers/patronus_dialog/data/car_sales_all.jsonl
   ```
   Result: 194 tasks (easy 24 + medium 98 + hard 78, though filenames in dependencies don't include counts).

### What remains

- **API keys**: Set up `env.yaml` at NeMo-RL root or export environment variables for the user model endpoint.
- **GPU**: Requires at least 1 GPU (config: `cluster.gpus_per_node: 1`).
- **Install patronus-nemo-gym-integrations**: `run-training.sh` handles this automatically, or manually: `uv pip install patronus/scripts/dependencies/patronus-nemo-gym-integrations`.
- **Data path override**: Default config points at `example.jsonl`. Pass override to use car sales data:
  ```
  data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_all.jsonl
  ```

### How to run

Via wrapper script:
```bash
patronus/scripts/run-training.sh --algorithm grpo_dialog \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    -- data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_all.jsonl
```

Or directly:
```bash
uv run python patronus/scripts/envs/dialog/run_grpo_dialog.py \
    --config patronus/scripts/envs/dialog/configs/grpo_dialog.yaml \
    data.train.data_path=3rdparty/Gym-workspace/Gym/resources_servers/patronus_dialog/data/car_sales_all.jsonl
```
