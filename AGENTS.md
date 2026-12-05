# Workspace Agent Guidelines

## Prompt History Tracking (Mandatory)
This project requires full transparency on LLM usage during the MLE case study presentation.

Whenever a significant user prompt is executed or a major design/implementation decision is made:
1. Log an entry in `docs/llm_prompts_log.md` (either via `python3 scripts/log_prompt.py ...` or direct edit).
2. Explicitly record:
   - **Prompt** (exact or faithful summary)
   - **Adopted**: what suggestions/code were kept
   - **Modified**: what was changed and why
   - **Discarded**: what was rejected or deferred and why
