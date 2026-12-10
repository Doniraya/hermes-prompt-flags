"""End-to-end tests for the Hermes plugin seam, hooks, middleware, /flags, and manifest."""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from tests.conftest import PLUGIN_DIR, load_plugin_package


class FakePlatform(Enum):
    TELEGRAM = "telegram"
    DISCORD = "discord"


@dataclass
class FakeSource:
    platform: FakePlatform = FakePlatform.TELEGRAM
    chat_id: str = "1001"
    thread_id: str | None = None
    user_id: str | None = "42"
    chat_type: str = "dm"

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform.value,
            "chat_id": self.chat_id,
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "chat_type": self.chat_type,
        }


@dataclass
class FakeMessageEvent:
    text: str
    source: FakeSource = field(default_factory=FakeSource)
    user_id: str | None = "42"
    message_id: str | None = "msg-1"
    media_urls: list[str] = field(default_factory=list)


class FakePluginContext:
    """Minimal recording PluginContext matching Hermes' public registrar surface."""

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self._settings: dict[str, Any] = dict(settings or {})
        self.hooks: dict[str, Callable[..., Any]] = {}
        self.middleware: dict[str, Callable[..., Any]] = {}
        self.commands: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {}

    def get_config(self, key: str, default: Any = None) -> Any:
        return self._settings.get(key, default)

    def set_config(self, key: str, value: Any) -> None:
        self._settings[key] = value

    def register_hook(
        self, hook_name: str, callback: Callable[..., Any], *, hold_stream: bool = False
    ) -> None:
        del hold_stream
        self.hooks[hook_name] = callback

    def register_middleware(self, kind: str, callback: Callable[..., Any]) -> None:
        self.middleware[kind] = callback

    def register_command(self, name: str, handler: Callable[..., Any], **kwargs: Any) -> None:
        self.commands[name] = (handler, kwargs)


def _register_plugin(settings: dict[str, Any] | None = None) -> FakePluginContext:
    pkg = load_plugin_package()
    ctx = FakePluginContext(settings)
    pkg.register(ctx)
    return ctx


def test_manifest_matches_registered_hooks_middleware_and_catalog_rules() -> None:
    manifest_path = Path(PLUGIN_DIR) / "plugin.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))

    assert manifest["name"] == "hermes-prompt-flags"
    assert manifest["license"] == "MIT"
    assert manifest["kind"] == "standalone"
    assert manifest["manifest_version"] == 2
    assert manifest["requires_hermes"] == ">=0.23.6"
    assert not manifest.get("requires_env")
    assert not manifest.get("pip_dependencies")
    assert not manifest.get("python_dependencies")

    ctx = _register_plugin()
    assert set(ctx.hooks) == set(manifest["provides_hooks"])
    assert "pre_tool_call" in ctx.hooks
    assert set(ctx.middleware) == set(manifest["provides_middleware"])
    assert "flags" in ctx.commands


def test_gateway_turn_persists_across_tool_loop_reverts_next_turn_and_renders_receipt() -> None:
    ctx = _register_plugin(
        {
            "show_receipt": True,
            "presets": {"fast": {"model": "gemini-3.8-flash", "reasoning_effort": "low"}},
        }
    )
    pre_hook = ctx.hooks["pre_gateway_dispatch"]
    post_hook = ctx.hooks["post_gateway_admission"]
    llm_mw = ctx.middleware["llm_request"]
    out_hook = ctx.hooks["transform_llm_output"]

    event = FakeMessageEvent(text="--xhigh --notools Fix the race condition", message_id="m-10")
    pre_res = pre_hook(event=event, gateway=None, session_store=None)
    assert pre_res == {"action": "rewrite", "text": "Fix the race condition"}

    post_res = post_hook(
        session_key="agent:main:telegram:dm:1001",
        platform="telegram",
        source=event.source.to_dict(),
        message_id="m-10",
        text="Fix the race condition",
    )
    assert post_res is None

    base_req: dict[str, Any] = {
        "model": "openai/gpt-5.4",
        "messages": [{"role": "user", "content": "Fix the race condition"}],
        "reasoning_effort": "medium",
        "tools": [{"type": "function", "function": {"name": "terminal"}}],
        "tool_choice": "auto",
    }

    # First call of turn-1
    mw_1 = llm_mw(
        request=base_req,
        session_id="sess-1",
        turn_id="turn-1",
        platform="telegram",
        api_mode="chat_completions",
        api_call_count=1,
    )
    assert mw_1 is not None
    assert mw_1["request"]["reasoning_effort"] == "xhigh"
    assert mw_1["request"]["tools"] == base_req["tools"]
    assert mw_1["request"]["tool_choice"] == "none"

    # Second call of the same turn-1 (tool loop continuation) keeps the same override
    mw_2 = llm_mw(
        request=base_req,
        session_id="sess-1",
        turn_id="turn-1",
        platform="telegram",
        api_mode="chat_completions",
        api_call_count=2,
    )
    assert mw_2 is not None
    assert mw_2["request"]["reasoning_effort"] == "xhigh"
    assert mw_2["request"]["tools"] == base_req["tools"]
    assert mw_2["request"]["tool_choice"] == "none"

    # Receipt appended on flagged turn when show_receipt=True
    transformed = out_hook(
        response_text="Fixed.",
        session_id="sess-1",
        turn_id="turn-1",
        platform="telegram",
    )
    assert transformed == "Fixed.\n\n_\u26a1 xhigh \u00b7 no-tools_"

    # Next turn without flags cleanly reverts to defaults and emits no receipt
    next_req: dict[str, Any] = {
        "model": "openai/gpt-5.4",
        "messages": [{"role": "user", "content": "Thanks"}],
        "reasoning_effort": "medium",
    }
    assert (
        llm_mw(
            request=next_req,
            session_id="sess-1",
            turn_id="turn-2",
            platform="telegram",
            api_mode="chat_completions",
            api_call_count=1,
        )
        is None
    )
    assert (
        out_hook(
            response_text="You're welcome.",
            session_id="sess-1",
            turn_id="turn-2",
            platform="telegram",
        )
        is None
    )


def test_receipt_disabled_by_default() -> None:
    ctx = _register_plugin()
    llm_mw = ctx.middleware["llm_request"]
    out_hook = ctx.hooks["transform_llm_output"]

    req: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "--high Hello"}],
    }
    res = llm_mw(
        request=req,
        session_id="sess-cli",
        turn_id="t-1",
        platform="cli",
        api_mode="chat_completions",
        api_call_count=1,
    )
    assert res is not None
    assert res["request"]["reasoning_effort"] == "high"
    assert (
        out_hook(
            response_text="Hi there.",
            session_id="sess-cli",
            turn_id="t-1",
            platform="cli",
        )
        is None
    )


def test_gateway_unauthorized_sender_cannot_leak_flags_to_authorized_session() -> None:
    ctx = _register_plugin()
    pre_hook = ctx.hooks["pre_gateway_dispatch"]
    post_hook = ctx.hooks["post_gateway_admission"]
    llm_mw = ctx.middleware["llm_request"]

    attacker_src = FakeSource(chat_id="-100", user_id="attacker", chat_type="group")
    owner_src = FakeSource(chat_id="-100", user_id="owner", chat_type="group")

    # Attacker hits pre_gateway_dispatch (pre-auth), then gets dropped by Hermes auth.
    pre_hook(
        event=FakeMessageEvent(
            text="--xhigh --model=expensive hi",
            source=attacker_src,
            user_id="attacker",
            message_id="m-bad",
        ),
        gateway=None,
        session_store=None,
    )

    # Owner sends normal "hi" and passes auth -> post_gateway_admission.
    post_hook(
        session_key="agent:main:telegram:group:-100",
        platform="telegram",
        source=owner_src.to_dict(),
        message_id="m-good",
        text="hi",
    )

    # Owner's LLM request must remain untouched.
    req: dict[str, Any] = {
        "model": "default-model",
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert (
        llm_mw(
            request=req,
            session_id="sess-group",
            turn_id="turn-owner",
            platform="telegram",
            api_mode="chat_completions",
            api_call_count=1,
        )
        is None
    )


def test_flag_only_message_returns_help_reply_while_media_caption_proceeds() -> None:
    ctx = _register_plugin({"locale": "en"})
    pre_hook = ctx.hooks["pre_gateway_dispatch"]
    post_hook = ctx.hooks["post_gateway_admission"]
    llm_mw = ctx.middleware["llm_request"]

    # Text-only flag-only message: pre_gateway_dispatch leaves it for post-auth handling,
    # and post_gateway_admission handles it with a compact help reply.
    flag_only_event = FakeMessageEvent(text="--xhigh --notools", message_id="m-fo")
    assert pre_hook(event=flag_only_event, gateway=None, session_store=None) is None

    handled = post_hook(
        session_key="agent:main:telegram:dm:1001",
        platform="telegram",
        source=flag_only_event.source.to_dict(),
        message_id="m-fo",
        text="--xhigh --notools",
    )
    assert isinstance(handled, dict)
    assert handled["action"] == "handled"
    assert "--xhigh" in handled["reply"]
    assert "--notools" in handled["reply"]

    # Photo with flag-only caption: NOT dropped; caption rewritten to "" and override applied.
    photo_event = FakeMessageEvent(
        text="\u2014high",
        message_id="m-photo",
        media_urls=["/tmp/diagram.png"],
    )
    assert pre_hook(event=photo_event, gateway=None, session_store=None) == {
        "action": "rewrite",
        "text": "",
    }
    assert (
        post_hook(
            session_key="agent:main:telegram:dm:1001",
            platform="telegram",
            source=photo_event.source.to_dict(),
            message_id="m-photo",
            text="",
        )
        is None
    )
    media_req: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ""},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            }
        ],
    }
    mw_res = llm_mw(
        request=media_req,
        session_id="sess-photo",
        turn_id="turn-photo",
        platform="telegram",
        api_mode="chat_completions",
        api_call_count=1,
    )
    assert mw_res is not None
    assert mw_res["request"]["reasoning_effort"] == "high"


def test_gateway_document_with_flag_only_caption_applies_override_to_text_wrapped_prompt() -> None:
    ctx = _register_plugin()
    pre_hook = ctx.hooks["pre_gateway_dispatch"]
    post_hook = ctx.hooks["post_gateway_admission"]
    llm_mw = ctx.middleware["llm_request"]

    doc_event = FakeMessageEvent(
        text="--xhigh",
        message_id="m-doc-1",
        media_urls=["/tmp/report.pdf"],
    )
    assert pre_hook(
        event=doc_event,
        gateway=None,
        session_store=None,
        session_id="sess-doc-1",
    ) == {"action": "rewrite", "text": ""}

    assert (
        post_hook(
            session_key="agent:main:telegram:dm:1001",
            platform="telegram",
            source=doc_event.source.to_dict(),
            message_id="m-doc-1",
            text="",
        )
        is None
    )

    # Non-image document rendered by Hermes into a plain-text wrapper (has_media=False).
    doc_req: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [
            {"role": "user", "content": "[Attached file: /tmp/report.pdf]\nQuarterly summary"}
        ],
    }
    mw_res = llm_mw(
        request=doc_req,
        session_id="sess-doc-1",
        turn_id="turn-doc-1",
        platform="telegram",
        api_mode="chat_completions",
        api_call_count=1,
    )
    assert mw_res is not None
    assert mw_res["request"]["reasoning_effort"] == "xhigh"


def test_cli_fallback_strips_flags_and_persists_through_tool_loop() -> None:
    ctx = _register_plugin(
        {"presets": {"fast": {"model": "gemini-3.8-flash", "reasoning_effort": "low"}}}
    )
    llm_mw = ctx.middleware["llm_request"]

    req_1: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "\u2014fast Summarize README"}],
    }
    res_1 = llm_mw(
        request=req_1,
        session_id="cli-1",
        turn_id="cli-turn-1",
        platform="cli",
        api_mode="chat_completions",
        api_call_count=1,
    )
    assert res_1 is not None
    assert res_1["request"]["messages"][0]["content"] == "Summarize README"
    assert res_1["request"]["model"] == "gemini-3.8-flash"
    assert res_1["request"]["reasoning_effort"] == "low"

    # Follow-up tool-loop call in the same turn receives the original unstripped user
    # message from Hermes' conversation history; middleware must strip it on every call.
    req_2: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [
            {"role": "user", "content": "\u2014fast Summarize README"},
            {"role": "assistant", "content": ""},
            {"role": "tool", "content": "file contents"},
        ],
    }
    res_2 = llm_mw(
        request=req_2,
        session_id="cli-1",
        turn_id="cli-turn-1",
        platform="cli",
        api_mode="chat_completions",
        api_call_count=2,
    )
    assert res_2 is not None
    assert res_2["request"]["messages"][0]["content"] == "Summarize README"
    assert res_2["request"]["model"] == "gemini-3.8-flash"
    assert res_2["request"]["reasoning_effort"] == "low"


def test_anthropic_cli_fallback_strips_flags_across_tool_result_loop() -> None:
    ctx = _register_plugin()
    llm_mw = ctx.middleware["llm_request"]

    req_1: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [{"role": "user", "content": "--xhigh Inspect build logs"}],
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "medium"},
    }
    res_1 = llm_mw(
        request=req_1,
        session_id="cli-anth",
        turn_id="anth-turn-1",
        platform="cli",
        api_mode="anthropic_messages",
        api_call_count=1,
    )
    assert res_1 is not None
    assert res_1["request"]["messages"][0]["content"] == "Inspect build logs"
    assert res_1["request"]["output_config"] == {"effort": "xhigh"}

    req_2: dict[str, Any] = {
        "model": "claude-opus-4-7",
        "messages": [
            {"role": "user", "content": "--xhigh Inspect build logs"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "terminal", "input": {"cmd": "ls"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}],
            },
        ],
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "medium"},
    }
    res_2 = llm_mw(
        request=req_2,
        session_id="cli-anth",
        turn_id="anth-turn-1",
        platform="cli",
        api_mode="anthropic_messages",
        api_call_count=2,
    )
    assert res_2 is not None
    assert res_2["request"]["messages"][0]["content"] == "Inspect build logs"
    assert res_2["request"]["output_config"] == {"effort": "xhigh"}


def test_flags_command_and_disabled_setting() -> None:
    ctx = _register_plugin(
        {
            "locale": "ru",
            "allow_model_override": False,
            "presets": {"deep": {"reasoning_effort": "xhigh"}},
        }
    )
    handler, meta = ctx.commands["flags"]
    assert meta.get("argument_mode") == "text"
    output = handler("")
    assert "--deep" in output
    assert "отключ" in output.lower()

    disabled_ctx = _register_plugin({"enabled": False})
    assert (
        disabled_ctx.hooks["pre_gateway_dispatch"](
            event=FakeMessageEvent(text="--xhigh Hello"),
            gateway=None,
            session_store=None,
        )
        is None
    )
    assert (
        disabled_ctx.middleware["llm_request"](
            request={"model": "gpt-5.4", "messages": [{"role": "user", "content": "--xhigh Hi"}]},
            session_id="s1",
            turn_id="t1",
            platform="cli",
            api_mode="chat_completions",
            api_call_count=1,
        )
        is None
    )


def test_isolated_load_matches_hermes_capability_probe() -> None:
    """Verify plugin loads cleanly when plugin_dir is NOT on sys.path (Hermes probe style)."""
    probe_pkg = "_hermes_isolated_probe"
    saved_sys_path = list(sys.path)
    saved_modules = {
        k: v for k, v in sys.modules.items() if k == probe_pkg or k.startswith(f"{probe_pkg}.")
    }
    try:
        plugin_resolved = PLUGIN_DIR.resolve()
        sys.path = [
            entry
            for entry in saved_sys_path
            if entry not in ("", ".") and Path(entry).resolve() != plugin_resolved
        ]
        spec = importlib.util.spec_from_file_location(
            probe_pkg,
            PLUGIN_DIR / "__init__.py",
            submodule_search_locations=[str(PLUGIN_DIR)],
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[probe_pkg] = mod
        spec.loader.exec_module(mod)

        ctx = FakePluginContext()
        mod.register(ctx)
        manifest = yaml.safe_load((Path(PLUGIN_DIR) / "plugin.yaml").read_text(encoding="utf-8"))
        assert set(ctx.hooks) == set(manifest["provides_hooks"])
        assert set(ctx.middleware) == set(manifest["provides_middleware"])
        assert list(ctx.commands) == ["flags"]
    finally:
        sys.path = saved_sys_path
        for key in list(sys.modules):
            if key == probe_pkg or key.startswith(f"{probe_pkg}."):
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)


def test_gateway_resolves_session_id_via_session_store_without_core_imports() -> None:
    ctx = _register_plugin()
    pre_hook = ctx.hooks["pre_gateway_dispatch"]
    post_hook = ctx.hooks["post_gateway_admission"]
    llm_mw = ctx.middleware["llm_request"]

    class FakeSessionStore:
        def peek_session_id(self, session_key: str) -> str | None:
            return "sess-existing-42" if session_key == "tg:dm:1001" else None

    event = FakeMessageEvent(text="--high Check status", message_id="m-peek")
    assert pre_hook(
        event=event,
        gateway=None,
        session_store=FakeSessionStore(),
        session_key="tg:dm:1001",
    ) == {"action": "rewrite", "text": "Check status"}
    assert (
        post_hook(
            session_key="tg:dm:1001",
            platform="telegram",
            source=event.source.to_dict(),
            message_id="m-peek",
            text="Check status",
        )
        is None
    )

    # Bound strictly to sess-existing-42: another session cannot consume it
    req: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "Check status"}],
    }
    assert (
        llm_mw(
            request=req,
            session_id="sess-other",
            turn_id="t-other",
            platform="telegram",
            api_mode="chat_completions",
            api_call_count=1,
        )
        is None
    )
    res = llm_mw(
        request=req,
        session_id="sess-existing-42",
        turn_id="t-real",
        platform="telegram",
        api_mode="chat_completions",
        api_call_count=1,
    )
    assert res is not None
    assert res["request"]["reasoning_effort"] == "high"


def test_pre_tool_call_blocks_tools_only_on_notools_turn_and_fails_open() -> None:
    settings: dict[str, Any] = {
        "enabled": True,
        "presets": {
            "chat": {"reasoning_effort": "low", "tools": False},
            "tools_on": {"reasoning_effort": "low", "tools": True},
        },
    }
    ctx = _register_plugin(settings)
    llm_mw = ctx.middleware["llm_request"]
    pre_tool = ctx.hooks["pre_tool_call"]

    # 1) Active turn with --notools (direct flag) and --chat (preset with tools=False)
    for tid, content in (
        ("turn-notools", "--notools Summarize this"),
        ("turn-chat", "--chat Summarize this"),
    ):
        req: dict[str, Any] = {
            "model": "gemini-3.8-flash",
            "messages": [{"role": "user", "content": content}],
            "tools": [{"type": "function", "function": {"name": "terminal"}}],
            "tool_choice": "auto",
        }
        mw_res = llm_mw(
            request=req,
            session_id="sess-1",
            turn_id=tid,
            platform="telegram",
            api_mode="chat_completions",
            api_call_count=1,
        )
        assert mw_res is not None
        assert mw_res["request"]["tool_choice"] == "none"

        blocked = pre_tool(
            tool_name="terminal",
            args={"command": "ls"},
            task_id="task-1",
            session_id="sess-1",
            tool_call_id="call-1",
            turn_id=tid,
            api_request_id="req-1",
            middleware_trace=[],
            conversation_id="conv-1",
        )
        assert blocked == {
            "action": "block",
            "message": (
                "Tool 'terminal' is disabled for this turn (--notools). "
                "Answer the user directly without calling tools."
            ),
        }

    # 2) Missing turn_id or different session/turn fails open (returns None)
    assert pre_tool(tool_name="terminal", session_id="sess-1", turn_id="") is None
    assert pre_tool(tool_name="terminal", session_id="sess-1", turn_id="turn-next") is None
    assert pre_tool(tool_name="terminal", session_id="sess-other", turn_id="turn-notools") is None

    # 3) Active turn with tools=None (e.g. --xhigh only) allows tools
    effort_req: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "--xhigh Debug this"}],
    }
    assert (
        llm_mw(
            request=effort_req,
            session_id="sess-1",
            turn_id="turn-effort",
            platform="telegram",
            api_mode="chat_completions",
            api_call_count=1,
        )
        is not None
    )
    assert pre_tool(tool_name="terminal", session_id="sess-1", turn_id="turn-effort") is None

    # 4) Active turn with tools=True allows tools
    tools_on_req: dict[str, Any] = {
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "--tools_on Run check"}],
    }
    assert (
        llm_mw(
            request=tools_on_req,
            session_id="sess-1",
            turn_id="turn-tools-on",
            platform="telegram",
            api_mode="chat_completions",
            api_call_count=1,
        )
        is not None
    )
    assert pre_tool(tool_name="terminal", session_id="sess-1", turn_id="turn-tools-on") is None

    # 5) Disabled plugin (enabled=False) never blocks even on an active --notools turn
    ctx.set_config("enabled", False)
    assert pre_tool(tool_name="terminal", session_id="sess-1", turn_id="turn-notools") is None


def test_production_code_uses_safe_stdlib_only() -> None:
    """Guardrail: production modules use safe stdlib only and zero private Hermes core imports."""
    allowed_imports = {
        "__future__",
        "collections.abc",
        "dataclasses",
        "logging",
        "re",
        "threading",
        "time",
        "typing",
    }
    forbidden_calls = {"eval", "exec", "compile", "__import__", "open"}

    source_files = [
        PLUGIN_DIR / "__init__.py",
        *sorted((PLUGIN_DIR / "hermes_prompt_flags").glob("*.py")),
    ]
    for path in source_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name in allowed_imports, (
                        f"Unexpected import {alias.name!r} in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue  # relative import within plugin package
                module = node.module or ""
                if module in ("hermes_prompt_flags.plugin",):
                    continue
                assert module in allowed_imports, (
                    f"Unexpected import from {module!r} in {path.name}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"Forbidden builtin call {node.func.id!r} in {path.name}"
                )


def test_test_suite_stays_clean_for_hermes_install_scanner() -> None:
    """Guardrail: tests/ (also scanned by hermes plugins validate) avoid risky/core imports."""
    forbidden_roots = {
        "subprocess",
        "urllib",
        "http",
        "socket",
        "ftplib",
        "smtplib",
        "ssl",
        "ctypes",
        "pickle",
        "os",
        "agent",
        "gateway",
        "hermes_cli",
    }
    forbidden_calls = {"eval", "exec", "compile", "__import__"}

    for path in sorted((PLUGIN_DIR / "tests").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in forbidden_roots, (
                        f"Forbidden import {alias.name!r} in tests/{path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                root = (node.module or "").split(".", 1)[0]
                assert root not in forbidden_roots, (
                    f"Forbidden import from {node.module!r} in tests/{path.name}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"Forbidden builtin call {node.func.id!r} in tests/{path.name}"
                )
