---
name: docs
description: "Documentation conventions for NeMo-RL. Validates docs/index.md entries for new or renamed docs, enforces Google-style docstrings, and ensures new features have matching docs. Use when adding or reviewing documentation, writing docstrings, updating docs/index.md, or creating new feature docs in NeMo-RL."
---

# Documentation Conventions

## Keep docs/index.md Up to Date

When a new markdown doc is added under `docs/**/*.md` or a markdown file is renamed, ensure that `docs/index.md` is updated and the document appears in the most appropriate section.

**Example entry format:**

```markdown
## Training
- [GRPO Training Guide](training/grpo.md)
- [DPO Training Guide](training/dpo.md)
```

After updating, verify the new entry links to the correct file path.

## Docstring Format

Use [Google style](https://google.github.io/styleguide/pyguide.html) docstrings for classes and functions. These are parseable by Sphinx.

**Example:**

```python
def compute_rewards(prompts: list[str], responses: list[str]) -> torch.Tensor:
    """Compute reward scores for prompt-response pairs.

    Args:
        prompts: Input prompts for the model.
        responses: Generated responses to score.

    Returns:
        Tensor of shape (batch_size,) with reward scores.
    """
```

For interfaces that may be used outside a file, prefer docstrings over comments. Comments should be reserved for code within a function or interfaces local to a file.

## Document New Features

When a new feature is added:

1. Find the best-matching doc in `docs/` or create a new one.
2. Add or update the entry in `docs/index.md`.
3. Verify the link resolves correctly.

Documentation changes are **not required** for bug fixes or CI-related changes.
