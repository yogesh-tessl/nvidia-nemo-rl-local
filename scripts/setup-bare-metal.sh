#!/usr/bin/env bash
# Setup script for running GRPO dialog training on bare metal with CUDA 12.8.
#
# Prerequisites:
#   - NVIDIA GPU(s) with drivers installed
#   - uv installed (https://astral.sh/uv)
#   - OPENAI_API_KEY env var set (for the user model in dialog)
#
# Usage:
#   export OPENAI_API_KEY=sk-...
#   bash scripts/setup-bare-metal.sh
#
# After setup, run training with:
#   bash scripts/run-bare-metal.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Step 1: Initialize git submodules ==="
git submodule update --init --recursive

echo ""
echo "=== Step 2: Install dependencies ==="
uv sync --extra vllm 2>&1 | tail -5

echo ""
echo "=== Step 3: Install additional packages ==="
uv pip install -e 3rdparty/Automodel-workspace/Automodel 2>&1 | tail -3
uv pip install -e 3rdparty/Gym-workspace/Gym 2>&1 | tail -3
uv pip install patronus/scripts/dependencies/patronus-nemo-gym-integrations 2>&1 | tail -3

echo ""
echo "=== Step 4: Apply Automodel meta tensor patch ==="
AUTOMODEL_FILE="3rdparty/Automodel-workspace/Automodel/nemo_automodel/components/utils/model_utils.py"
if grep -q 'local_sq_norm = local_sq_norm.item()' "$AUTOMODEL_FILE" && ! grep -q 'local_sq_norm.is_meta' "$AUTOMODEL_FILE"; then
    sed -i 's/    if isinstance(local_sq_norm, torch.Tensor):/    if isinstance(local_sq_norm, torch.Tensor):\n        if local_sq_norm.is_meta:\n            local_sq_norm = 0.0\n        el/' "$AUTOMODEL_FILE"
    # Use python for a cleaner patch
    python3 -c "
import re
path = '$AUTOMODEL_FILE'
content = open(path).read()
old = '''    if isinstance(local_sq_norm, torch.Tensor):
        local_sq_norm = local_sq_norm.item()'''
new = '''    if isinstance(local_sq_norm, torch.Tensor):
        if local_sq_norm.is_meta:
            local_sq_norm = 0.0
        else:
            local_sq_norm = local_sq_norm.item()'''
content = content.replace(old, new)
open(path, 'w').write(content)
print('  Patched: $AUTOMODEL_FILE')
"
else
    echo "  Already patched or file not found, skipping."
fi

echo ""
echo "=== Step 5: Copy overlay files into Gym submodule ==="
NEMO_GYM="3rdparty/Gym-workspace/Gym"
DEPS="patronus/scripts/dependencies"
cp -r "$DEPS/resources_servers/patronus_dialog" "$NEMO_GYM/resources_servers/"
cp -r "$DEPS/responses_api_agents/patronus_dialog_agent" "$NEMO_GYM/responses_api_agents/"
cp -r "$DEPS/patronus-nemo-gym-integrations" "$NEMO_GYM/"
echo "  Overlay files copied."

echo ""
echo "=== Step 6: Hardcode NeMo-Gym config (bypass OmegaConf interpolation) ==="
DIALOG_CONFIG="$NEMO_GYM/resources_servers/patronus_dialog/configs/patronus_dialog.yaml"

if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "  WARNING: OPENAI_API_KEY not set. You will need to edit $DIALOG_CONFIG manually."
    OPENAI_API_KEY="YOUR_API_KEY_HERE"
fi

cat > "$DIALOG_CONFIG" << YAML
patronus_dialog:
  resources_servers:
    patronus_dialog:
      entrypoint: app.py
      domain: agent
      verified: false

patronus_dialog_agent:
  responses_api_agents:
    patronus_dialog_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: patronus_dialog
      model_server:
        type: responses_api_models
        name: policy_model
      user_model_server:
        type: responses_api_models
        name: user_model
      max_turns: 25
      stop_token: "###STOP###"

# User model server.
user_model:
  responses_api_models:
    openai_model:
      entrypoint: app.py
      openai_base_url: https://api.openai.com/v1
      openai_api_key: ${OPENAI_API_KEY}
      openai_model: gpt-4o
YAML
echo "  Written: $DIALOG_CONFIG"

echo ""
echo "=== Step 7: Create env.yaml ==="
cat > "$NEMO_GYM/env.yaml" << YAML
user_base_url: https://api.openai.com/v1
user_api_key: ${OPENAI_API_KEY}
user_model_name: gpt-4o
max_turns: 25
YAML
echo "  Written: $NEMO_GYM/env.yaml"

echo ""
echo "=== Step 8: Add agent_ref to JSONL data files ==="
DATA_DIR="$NEMO_GYM/resources_servers/patronus_dialog/data"
python3 -c "
import json, glob

files = glob.glob('${DATA_DIR}/*.jsonl')
for fpath in files:
    lines = open(fpath).readlines()
    if not lines:
        continue
    # Check if agent_ref already present
    first = json.loads(lines[0])
    if 'agent_ref' in first:
        print(f'  Skipped (already has agent_ref): {fpath}')
        continue
    with open(fpath, 'w') as f:
        for line in lines:
            row = json.loads(line)
            row['agent_ref'] = {'type': 'responses_api_agents', 'name': 'patronus_dialog_agent'}
            f.write(json.dumps(row) + '\n')
    print(f'  Updated {len(lines)} rows: {fpath}')
"

echo ""
echo "=== Step 9: Create train/val splits ==="
cat "$DATA_DIR/car_sales_easy.jsonl" "$DATA_DIR/car_sales_medium.jsonl" > "$DATA_DIR/car_sales_train.jsonl"
TRAIN_COUNT=$(wc -l < "$DATA_DIR/car_sales_train.jsonl")
VAL_COUNT=$(wc -l < "$DATA_DIR/car_sales_hard.jsonl")
echo "  Train: car_sales_train.jsonl ($TRAIN_COUNT tasks = easy + medium)"
echo "  Val:   car_sales_hard.jsonl ($VAL_COUNT tasks)"

echo ""
echo "=== Setup complete! ==="
echo ""
echo "To run training:"
echo "  bash scripts/run-bare-metal.sh --gpus 2,3,4,5,6,7"
echo ""
echo "See BARE_METAL_GUIDE.md for full documentation."
