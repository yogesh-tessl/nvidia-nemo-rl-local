#!/bin/bash
# Post-validation script: compute mean-only reward from REWARD_LOG lines in Ray logs.
# Usage: bash compute_val_mean_reward.sh [session_dir]
#
# Greps the NeMo-Gym resource server logs for REWARD_LOG lines and computes
# the mean-only reward (what the old mean reward function would have scored).
# This allows comparing across different training reward functions.

SESSION_DIR=${1:-$(ls -dt /workspace/yoshinari/tmp/ray/ray/session_*/ 2>/dev/null | head -1)}

if [ -z "$SESSION_DIR" ]; then
    echo "No Ray session found."
    exit 1
fi

echo "Session: $SESSION_DIR"
echo ""

# Find REWARD_LOG lines
LOG_LINES=$(grep -rh "REWARD_LOG" "${SESSION_DIR}logs/" 2>/dev/null)

if [ -z "$LOG_LINES" ]; then
    echo "No REWARD_LOG lines found. The resource server may not have the print() logging."
    echo "Check that app.py has: print(f\"REWARD_LOG session=... reward=... mean_only=...\")"
    exit 1
fi

echo "$LOG_LINES" | python3 -c "
import sys, re

rewards = []
mean_onlys = []
mins = []

for line in sys.stdin:
    m = re.search(r'reward=([0-9.]+)\s+mean_only=([0-9.]+)\s+min=([0-9.]+)', line)
    if m:
        rewards.append(float(m.group(1)))
        mean_onlys.append(float(m.group(2)))
        mins.append(float(m.group(3)))

if not rewards:
    print('No parseable REWARD_LOG lines found.')
else:
    perfects_train = sum(1 for r in rewards if r == 1.0)
    perfects_mean = sum(1 for r in mean_onlys if r == 1.0)
    print(f'Total REWARD_LOG entries: {len(rewards)}')
    print(f'')
    print(f'Training reward ((min+mean)/2):')
    print(f'  Mean: {sum(rewards)/len(rewards):.3f}, Perfects: {perfects_train}')
    print(f'')
    print(f'Mean-only reward (for comparability):')
    print(f'  Mean: {sum(mean_onlys)/len(mean_onlys):.3f}, Perfects: {perfects_mean}')
    print(f'')
    print(f'Min scores:')
    print(f'  Mean: {sum(mins)/len(mins):.3f}, Zero-mins: {sum(1 for m in mins if m == 0.0)}')
"
