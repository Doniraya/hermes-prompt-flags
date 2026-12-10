![hermes-prompt-flags](assets/banner.png)

# hermes-prompt-flags

Per-message CLI-style prompt flags (`--xhigh`, `--notools`, `--model=<id>`, and custom presets) for [Hermes Agent](https://github.com/NousResearch/hermes-agent) to override reasoning effort, tools, or model for a single turn.

- **Pure Python stdlib** — zero pip dependencies, zero network calls, zero telemetry, zero secret access.
- **100% public Hermes Plugin API** — no core patches or private `GatewayRunner` hacks (`pre_gateway_dispatch`, `post_gateway_admission`, `pre_tool_call`, `llm_request` middleware, `transform_llm_output`, `/flags` command).
- **One-shot per turn** — overrides persist across every step of a multi-step tool-calling loop (`turn_id`), then automatically revert to your profile defaults on the next message.
- **Mobile & media friendly** — normalizes iOS/Android auto-converted em-dashes (`—xhigh`) and en-dashes (`–fast`), and parses Telegram/gateway photo and document captions.

## Built-in Flags

Flags are recognized **only** as a prefix at the start or a suffix at the end of a message (multiple adjacent flags are allowed at either end). Flags in the middle of prose or inside inline/fenced code blocks are never touched.

| Flag | Effect |
| --- | --- |
| `--none`, `--minimal`, `--low`, `--medium`, `--high`, `--xhigh`, `--max` | Set reasoning effort for this turn (clamped to the provider's wire vocabulary). |
| `--effort=<level>` | Explicit key-value form of reasoning effort (`none`..`max`). |
| `--notools` | Disable tool calling for this turn by setting `tool_choice="none"` (`{"type": "none"}` on Anthropic) while preserving `tools` and the prompt cache, backed by a `pre_tool_call` defense-in-depth block if a proxy ignores `tool_choice`. |
| `--model=<id>` | Override the model for this turn (subject to `allow_model_override` and `allowed_models`). |
| `--<preset>` | Apply a user-defined preset from `settings.presets` (can combine `reasoning_effort`, `model`, `tools`, `temperature`, `max_tokens`). |

### Parsing & Safety Rules

- **Unknown flags pass through untouched** — messages like `git commit --amend` are never treated as an error or stripped.
- **Last flag wins** — in `--low Explain this --xhigh`, `xhigh` wins.
- **Mobile dash normalization** — leading `—` and `–` are accepted on recognized flag tokens (e.g. `—xhigh —notools ...`); prose dashes like `— hello` pass through unchanged.
- **Code & prose protection** — flags inside prose, inline code (`` `--xhigh` ``), or fenced code blocks (` ```...``` `) are ignored.
- **Flag-only messages** — sending only flags without prompt text or media never sends an empty prompt to the LLM; on gateway surfaces the turn is handled cleanly with a compact `/flags` usage reply (after user authorization), and on middleware fallback it passes through safely without creating an empty user message.
- **Slash commands** — messages starting with `/` are never parsed for prompt flags.
- **Pre-auth isolation** — `pre_gateway_dispatch` runs before gateway authorization; pending overrides are isolated by `(platform, chat_id, thread_id, user_id)` and require `post_gateway_admission` confirmation so unauthorized senders cannot influence authorized sessions.

## Installation

Install directly from GitHub with Hermes Agent (`>=0.23.6`), pinned to a 40-character commit SHA:

```bash
hermes plugins install https://github.com/Doniraya/hermes-prompt-flags@<40-char-commit-sha>
```

Or enable it in your profile's `config.yaml`:

```yaml
plugins:
  entries:
    hermes-prompt-flags:
      enabled: true
      settings:
        allow_model_override: true
        allowed_models: []
        show_receipt: false
        locale: en
        presets:
          fast:
            model: gemini-3.8-flash
            reasoning_effort: low
          deep:
            reasoning_effort: xhigh
          chat:
            reasoning_effort: low
            tools: false
```

### Client / Restricted Profile Example

To prevent ad-hoc `--model=<id>` overrides while still allowing admin-defined presets (including presets that specify `model`), reasoning flags, and `--notools`:

```yaml
plugins:
  entries:
    hermes-prompt-flags:
      enabled: true
      settings:
        allow_model_override: false
        locale: ru
        presets:
          fast:
            model: gemini-3.8-flash
            reasoning_effort: low
          deep:
            reasoning_effort: xhigh
          chat:
            reasoning_effort: low
            tools: false
```

## Configuration Reference (`config_schema`)

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | `bool` | `true` | Master switch to enable or disable the plugin. |
| `allow_model_override` | `bool` | `true` | Allow ad-hoc `--model=<id>` flags. When `false`, ad-hoc `--model` is ignored while configured `presets`, reasoning flags, and `--notools` continue to work. |
| `allowed_models` | `list[str]` | `[]` | Optional allowlist for ad-hoc `--model=<id>`. Empty list allows any model when `allow_model_override` is `true`. |
| `presets` | `dict` | `{}` | Map of preset name to override dict supporting any combination of `reasoning_effort`, `model`, `tools` (`bool`), `temperature` (`float`), and `max_tokens` (`int`). |
| `show_receipt` | `bool` | `false` | When `true`, append a compact single-line receipt (e.g. `_⚡ xhigh · no-tools_`) via `transform_llm_output` on turns where flags were applied. |
| `locale` | `str` | `"en"` | Language for `/flags` help and flag-only replies (`"en"` or `"ru"`). |
| `pending_ttl_seconds` | `float` | `120.0` | Maximum lifetime in seconds for pending gateway overrides waiting to bind to an LLM turn. |

## Usage Examples

- Prefix flags: `--xhigh --notools Explain this stack trace without running tools`
- Suffix preset: `Summarize this article --fast`
- Mobile keyboard em-dash: `—xhigh Compare these two migration plans`
- Telegram/gateway photo or document caption: `--high Inspect the architecture diagram`
- Show active flags, model policy, and profile presets: `/flags`

## Cross-Provider `api_mode` Support

Inside `llm_request` middleware, overrides are shaped cleanly for all three Hermes provider wire modes:

- **`chat_completions`** (OpenAI-compatible, custom proxies, OpenRouter, xAI, Ollama): preserves the existing carrier style (`reasoning_effort`, `extra_body.reasoning_effort`, or `extra_body.reasoning.effort`), falling back to `reasoning_effort`, with local effort clamping. When `--notools` is active and `tools` are present, keeps `tools` intact (preserving the prompt cache and preventing providers from auto-reconstructing tools from prior `tool_calls` history) and sets `tool_choice="none"`.
- **`codex_responses`**: updates `reasoning.effort` with local Codex wire clamping (`minimal` → `low`, `none` handled cleanly per model tier), maps preset `max_tokens` to `max_output_tokens`, and sets `tool_choice="none"` when `--notools` is active with `tools` present.
- **`anthropic_messages`**: on `--none`, strips `output_config.effort` and sends `thinking={"type": "disabled"}` on adaptive models (Claude 4.6, 4.7, 4.8+, Kimi/Moonshot), `thinking={"type": "between_tools"}` on Claude Sonnet 5.5, or omits `thinking` on mandatory-thinking families (Claude Opus 5.5, Fable, Mythos) and legacy manual-thinking models; maps `minimal..max` to adaptive `thinking` + `output_config.effort` on Claude 4.6+ / Kimi or manual `thinking.budget_tokens` on legacy models; safely omits preset `temperature` and strips inherited `temperature`/`top_p`/`top_k` on Claude 4.7+ models that forbid sampling parameters; sets `tool_choice={"type": "none"}` when `--notools` is active with `tools` present (preserving `tools` and the prompt cache).

## Disclosure

- **No network access:** This plugin makes zero outbound HTTP/socket calls and has no third-party dependencies.
- **No telemetry or disk persistence:** Turn overrides are held strictly in memory with a short TTL and bounded eviction; no analytics or telemetry are collected.
- **No credential or secret access:** The plugin never reads environment variables, API keys, or secret stores.
- **No self-updating code:** Updates happen only through Hermes' pinned-SHA plugin update mechanism.
- **Prompt-cache caveat:** Changing reasoning effort or switching models on a mid-conversation turn can invalidate your provider's prompt cache for that turn (causing full input-token pricing on that turn).

## Development

```bash
uv venv
uv pip install -e . --group dev  # or: uv pip install pytest ruff mypy pyyaml types-pyyaml
pytest
ruff check .
mypy hermes_prompt_flags tests
```

## License

[MIT](LICENSE)
