"""hermes-prompt-flags — per-message CLI-style prompt flags for Hermes Agent."""

from __future__ import annotations

if __package__:
    from .hermes_prompt_flags.plugin import register
else:
    from hermes_prompt_flags.plugin import register

__all__ = ["register"]
