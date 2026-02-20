# Repo Sync Guide

This is a private downstream of [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL). We track upstream via a second remote and merge periodically.

## Initial Setup (one-time)

```bash
git clone git@github.com:patronus-ai/nvidia-nemo-rl.git
cd nvidia-nemo-rl

# Add NVIDIA as upstream (fetch-only)
git remote add upstream https://github.com/NVIDIA-NeMo/RL.git
git remote set-url --push upstream no_push   # prevent accidental pushes

# Verify: upstream push should show "no_push"
git remote -v

# Initialize submodules
git submodule update --init --recursive
```

## Update from Upstream

```bash
git checkout main
git fetch upstream
git merge --no-ff upstream/main
git submodule update --init --recursive
git push origin main
```

If there are merge conflicts, resolve them, then `git merge --continue`.

## Rules

- **Always push to `origin`**, never to `upstream`
- The `no_push` guard makes `git push upstream` fail, but stay mindful
- Use `--no-ff` merges to keep upstream sync points visible in history
- Always update submodules after merging -- NeMo RL pins specific commits of NeMo and Megatron