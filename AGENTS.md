# AGENTS.md

Repo-specific invariants that configs do not express:

- **Package layout:** Implementation lives in `hermes_prompt_flags/` so `mypy --strict` and `pytest` resolve relative imports cleanly even when the checkout directory name contains hyphens (`hermes-prompt-flags`). Root `__init__.py` is a thin facade with an `if __package__:` guard so both Hermes' `spec_from_file_location(..., submodule_search_locations=[plugin_dir])` loader and plain `pytest` discovery work.
- **Gateway hooks (Hermes `>=0.23.6`):** `pre_gateway_dispatch` runs *before* user authorization and its `{"action": "skip"}` silently drops events without sending a reply. Keep `post_gateway_admission` wired: it runs strictly *after* authorization, confirms pending overrides against unauthorized-sender leakage, and handles flag-only messages via `{"action": "handled", "reply": ...}`.
- **Tool-loop fallback invariant:** `llm_request` middleware rewrites a copy of `api_kwargs` without mutating Hermes' in-memory `agent.messages`. Always strip recognized flags on `api_call_count >= 2` as well as call 1 when a turn entered via middleware fallback.
- **Manifest schema & Catalog Rule 9:** Hermes `plugin.yaml` v2 validates `provides_tools`, `provides_hooks`, and `provides_middleware` only (there is no `provides_commands` field). Keep the repo free of `subprocess`/network/secret calls (including under `tests/`, which `hermes plugins validate` scans) and zero private Hermes core imports (`agent.*`, `gateway.*`, `hermes_cli.*`).
- **Disabling tools (`--notools`):** Keep non-empty `tools` intact and set `tool_choice="none"` (`{"type": "none"}` on `anthropic_messages`) so prompt caches stay warm and OpenAI/Gemini proxies cannot auto-reconstruct tool declarations from prior `tool_calls` history. Only strip `tool_choice` when `tools` is absent/empty.
- **Verification:** Run `ruff check .`, `ruff format --check .`, `mypy hermes_prompt_flags tests`, and `pytest -v`.
