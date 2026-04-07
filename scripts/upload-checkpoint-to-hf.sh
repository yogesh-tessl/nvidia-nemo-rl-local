#!/usr/bin/env bash
# Upload a GRPO checkpoint to HuggingFace.
#
# Usage:
#   bash scripts/upload-checkpoint-to-hf.sh \
#       --checkpoint results/grpo-dialog/step_145 \
#       --repo PatronusAI/Qwen3-4B-CarSales-Dialog-GRPO \
#       --hf-token hf_...
#
# Requires: huggingface_hub installed in the venv

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

CHECKPOINT=""
REPO=""
HF_TOKEN="${HF_TOKEN:-}"
COMMIT_MSG=""
PRIVATE="true"
WANDB_URL=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint)  CHECKPOINT="$2"; shift 2 ;;
        --repo)        REPO="$2"; shift 2 ;;
        --hf-token)    HF_TOKEN="$2"; shift 2 ;;
        --message)     COMMIT_MSG="$2"; shift 2 ;;
        --wandb-url)   WANDB_URL="$2"; shift 2 ;;
        --private)     PRIVATE="true"; shift ;;
        *)             echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ -z "$CHECKPOINT" ]]; then
    echo "ERROR: --checkpoint is required"
    echo "Usage: $0 --checkpoint results/grpo-dialog/step_N --repo PatronusAI/model-name"
    exit 1
fi
if [[ -z "$REPO" ]]; then
    echo "ERROR: --repo is required"
    exit 1
fi
if [[ -z "$HF_TOKEN" ]]; then
    echo "ERROR: --hf-token is required (or set HF_TOKEN env var)"
    exit 1
fi

# Validate checkpoint structure
CONSOLIDATED="$CHECKPOINT/policy/weights/model/consolidated"
TOKENIZER="$CHECKPOINT/policy/tokenizer"

if [[ ! -d "$CONSOLIDATED" ]]; then
    echo "ERROR: No consolidated checkpoint found at $CONSOLIDATED"
    echo "Make sure save_consolidated: true was set in the config."
    exit 1
fi
if [[ ! -d "$TOKENIZER" ]]; then
    echo "ERROR: No tokenizer found at $TOKENIZER"
    exit 1
fi

STEP=$(basename "$CHECKPOINT")
if [[ -z "$COMMIT_MSG" ]]; then
    COMMIT_MSG="Upload $STEP checkpoint"
fi

echo "=== Uploading checkpoint to HuggingFace ==="
echo "  Checkpoint: $CHECKPOINT"
echo "  Repo: $REPO"
echo "  Step: $STEP"
echo ""

# Set LD_LIBRARY_PATH for CUDA 12.8 compatibility
NVJITLINK_PATH="$REPO_ROOT/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib"
if [ -d "$NVJITLINK_PATH" ]; then
    export LD_LIBRARY_PATH="$NVJITLINK_PATH:${LD_LIBRARY_PATH:-}"
fi

HF_TOKEN="$HF_TOKEN" .venv/bin/python3 -c "
import os, shutil, json, yaml
from huggingface_hub import HfApi

token = os.environ['HF_TOKEN']
api = HfApi(token=token)
print('Logged in as:', api.whoami()['name'])

repo_id = '$REPO'
checkpoint = '$CHECKPOINT'
consolidated = '$CONSOLIDATED'
tokenizer = '$TOKENIZER'
private = $( [[ "$PRIVATE" == "true" ]] && echo "True" || echo "False" )
commit_msg = '$COMMIT_MSG'

# Prepare upload directory
upload_dir = checkpoint + '_hf_upload'
if os.path.exists(upload_dir):
    shutil.rmtree(upload_dir)
os.makedirs(upload_dir)

# Copy consolidated model
for f in os.listdir(consolidated):
    shutil.copy(os.path.join(consolidated, f), upload_dir)
print(f'Copied {len(os.listdir(consolidated))} model files')

# Copy tokenizer
for f in os.listdir(tokenizer):
    shutil.copy(os.path.join(tokenizer, f), upload_dir)
print(f'Copied tokenizer files')

# Copy training_info.json if exists
info_file = os.path.join(checkpoint, 'training_info.json')
if os.path.exists(info_file):
    shutil.copy(info_file, upload_dir)
    print('Copied training_info.json')

# Copy config.yaml as training_config.yaml to avoid confusion with HF's config.json
config_file = os.path.join(checkpoint, 'config.yaml')
training_config = {}
if os.path.exists(config_file):
    shutil.copy(config_file, os.path.join(upload_dir, 'training_config.yaml'))
    with open(config_file) as f:
        training_config = yaml.safe_load(f) or {}
    print('Copied config.yaml -> training_config.yaml')

# Load training info for the model card
training_info = {}
if os.path.exists(info_file):
    with open(info_file) as f:
        training_info = json.load(f)

# Generate model card
step_name = os.path.basename(checkpoint)
wandb_url = '$WANDB_URL'

# Auto-detect wandb URL from config if not provided
if not wandb_url and training_config:
    try:
        import wandb
        wandb_project = training_config.get('logger', {}).get('wandb', {}).get('project', '')
        wandb_entity = wandb.Api().default_entity
        if wandb_project and wandb_entity:
            # Find the most recent run in this project
            runs = wandb.Api().runs(f'{wandb_entity}/{wandb_project}', order='-created_at', per_page=1)
            if runs:
                wandb_url = runs[0].url
                print(f'Auto-detected wandb URL: {wandb_url}')
    except Exception as e:
        print(f'Could not auto-detect wandb URL: {e}')

if wandb_url:
    badge_img = 'https://raw.githubusercontent.com/wandb/assets/main/wandb-github-badge-28.svg'
    wandb_badge = f'[<img src={chr(34)}{badge_img}{chr(34)} alt={chr(34)}Visualize in W&B{chr(34)} width={chr(34)}150{chr(34)} height={chr(34)}24{chr(34)}/>]({wandb_url})'
else:
    wandb_badge = ''
model_name = training_config.get('policy', {}).get('model_name', 'Unknown')
lr = training_config.get('policy', {}).get('optimizer', {}).get('kwargs', {}).get('lr', 'N/A')
batch_size = training_config.get('policy', {}).get('train_global_batch_size', 'N/A')
max_seq_len = training_config.get('policy', {}).get('max_total_sequence_length', 'N/A')
num_epochs = training_config.get('grpo', {}).get('max_num_epochs', 'N/A')
num_prompts = training_config.get('grpo', {}).get('num_prompts_per_step', 'N/A')
num_gens = training_config.get('grpo', {}).get('num_generations_per_prompt', 'N/A')

readme = f'''---
license: apache-2.0
base_model: {model_name}
tags:
- grpo
- reinforcement-learning
- dialog
- car-sales
- nemo-rl
---

# {repo_id.split('/')[-1]}

GRPO-trained model for car sales dialog tasks using [NVIDIA NeMo-RL](https://github.com/NVIDIA-NeMo/RL) and [Patronus Gym](https://github.com/patronus-ai) dialog environments.

## Training Details

| Parameter | Value |
|-----------|-------|
| Base model | {model_name} |
| Algorithm | GRPO |
| Checkpoint | {step_name} |
| Learning rate | {lr} |
| Batch size | {batch_size} |
| Max sequence length | {max_seq_len} |
| Max epochs | {num_epochs} |
| Prompts per step | {num_prompts} |
| Generations per prompt (group size) | {num_gens} |

{wandb_badge}

## Training Environment

The model was trained on car sales dialog tasks where:
- **Policy model** (assistant): This model, trained via GRPO
- **User model** (customer): gpt-4o via OpenAI API
- **Environment**: Patronus Gym dialog with tool calling (database queries, CRM operations)
- **Rewards**: Stop signal correctness, action call accuracy, database state verification

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{repo_id}")
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
```

## Files

- `training_config.yaml` - Full GRPO training hyperparameters
- `training_info.json` - Training metrics at checkpoint step

## Framework

- [NVIDIA NeMo-RL](https://github.com/NVIDIA-NeMo/RL) for GRPO training
- [Patronus Gym](https://github.com/patronus-ai) for dialog environment and rewards
- [NeMo-Gym](https://github.com/NVIDIA-NeMo/Gym) for environment orchestration
'''

with open(os.path.join(upload_dir, 'README.md'), 'w') as f:
    f.write(readme)
print('Generated README.md model card')

print(f'Upload directory contents: {os.listdir(upload_dir)}')

# Create repo
api.create_repo(repo_id, exist_ok=True, private=private)

# Upload
print(f'Uploading to {repo_id}...')
api.upload_folder(
    folder_path=upload_dir,
    repo_id=repo_id,
    commit_message=commit_msg,
)
print(f'Done! https://huggingface.co/{repo_id}')

# Cleanup
shutil.rmtree(upload_dir)
"
