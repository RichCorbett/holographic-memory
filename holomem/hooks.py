"""Hook entry points for Claude Code and Codex CLI: one JSON object on stdin, at most one on stdout, always exit 0.

Both clients send ``session_id``, ``cwd`` and, for UserPromptSubmit, ``prompt``; both take
``{"hookSpecificOutput": {"hookEventName": ..., "additionalContext": ...}}`` and add the text to the model's context.
A hook that fails, exits 2 or runs out its client's timeout blocks the person's prompt (Claude Code) or is reported as
a hook failure, so nothing here may: every error ends in an empty answer, and the work runs under a deadline
(``hook_deadline_seconds``, 8 s by default, below Claude Code's 30 s) after which the hook gives up silently. What went
wrong is logged by its kind only to ``$HOLOMEM_HOME/holomem.log``: a message may quote a fact.

The deadline is fixed before the work starts and handed down (``Budget``): optional work — search by meaning,
rescoring, the journal's receipt, auto_extract, the journal's daily retention — takes only what is left of it, so it
never makes the hook lose a block that was ready.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
import threading
import time

from . import config
from .memory import Context, open_memory
from .recall import Budget, own_words, recall, trivial

logger = logging.getLogger("holomem")
EVENTS = {"user-prompt": "UserPromptSubmit", "session-start": "SessionStart"}
EXTRACT_MIN_LEFT = 2.5  # seconds of the deadline auto_extract needs (it writes to the store)
_STATE_OPEN_WAIT = 0.25  # seconds opening state.db may take (schema/migration wait bounded off hook budget)


def _log_to_file(cfg: config.Config) -> None:
    try:
        cfg.home.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(cfg.home / "holomem.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
    except OSError:
        pass


def answer(event: str, text: str) -> str:
    if not text:
        return ""
    return json.dumps({"hookSpecificOutput": {"hookEventName": EVENTS[event], "additionalContext": text}})


def run(event: str, client: str, payload: dict, cfg: config.Config, budget: Budget | None = None, *,
        plugin: bool = False) -> str:
    """The hook's stdout for *payload* ("" for nothing), within *budget* (no deadline when None)."""
    budget = budget or Budget()
    ctx = Context(client=client, session_id=str(payload.get("session_id") or ""), cwd=str(payload.get("cwd") or ""),
                  plugin=plugin)
    if event == "session-start":
        from .session import block

        budget.step("open")
        memory = open_memory(cfg, ctx, nowait=True)
        try:
            return answer(event, block(cfg, memory, scoped_out=cfg.scope == "project" and not ctx.cwd,
                                       client=client, cwd=ctx.cwd))
        finally:
            if memory:
                memory.close()
    prompt = payload.get("prompt")
    if not isinstance(prompt, str):
        return ""
    prompt = own_words(prompt)  # a task's notification or another session's report is not the person's: no recall
    if trivial(prompt) or cfg.problems:
        return ""
    from .engine.text import is_greeting  # multi-word courtesies in the engine's languages; no numpy, no store

    if is_greeting(prompt):
        return ""
    budget.step("open")
    memory = open_memory(cfg, ctx, nowait=True)
    if memory is None:
        return ""
    try:
        from .rescore import RESERVE
        from .state import State, _busy

        try:
            state = State(cfg.state_path, wait=max(0.0, min(_STATE_OPEN_WAIT, budget.left() - RESERVE)))
        except sqlite3.OperationalError as exc:
            if not _busy(exc):
                raise
            logger.warning("holomem: state.db busy at open; continuing without turn bookkeeping or optional endpoints")
            state = None
        try:
            text = recall(memory, state, ctx, prompt, budget)
            # after recall: a sentence stored now is not handed back in the same turn
            if cfg.auto_extract and budget.left() >= EXTRACT_MIN_LEFT:
                from .extract import extract

                budget.step("extract")
                extract(memory, ctx, prompt)
        finally:
            if state is not None:
                state.close()
        return answer(event, text)
    finally:
        memory.close()


def main(event: str, client: str, stdin: bytes, *, plugin: bool = False) -> int:
    """Read, answer within the deadline, exit 0 whatever happens. As the plugin (*plugin*), say nothing where
    `holomem install claude-code` hooks run too: the person would get every recall twice."""
    if event not in EVENTS:
        return 0
    try:
        cfg = config.load()
    except Exception:  # noqa: BLE001 - not even the settings: say nothing rather than block the prompt
        return 0
    _log_to_file(cfg)
    try:
        payload = json.loads(stdin.decode("utf-8", errors="replace") or "{}")
    except ValueError:
        logger.warning("holomem: %s hook got stdin that is not JSON", event)
        return 0
    if not isinstance(payload, dict):
        return 0
    if plugin:
        from .install import installed_for_claude

        if installed_for_claude(str(payload.get("cwd") or "")):
            return 0
    result: list[str] = []
    budget = Budget(time.monotonic() + cfg.hook_deadline_seconds)

    def work() -> None:
        try:
            result.append(run(event, client, payload, cfg, budget, plugin=plugin))
        except Exception as exc:  # noqa: BLE001 - logged by kind; the prompt goes on without memory
            logger.warning("holomem: %s hook failed (%s)", event, type(exc).__name__)

    thread = threading.Thread(target=work, name="holomem-hook", daemon=True)
    thread.start()
    thread.join(cfg.hook_deadline_seconds)
    if thread.is_alive():
        # where the time went: a busy store, a slow endpoint and a slow machine look alike from outside
        where = f"still in {budget.current()} ({budget.trail()})" if budget.current() else "before its first step"
        logger.warning("holomem: %s hook gave up after %.1f s, %s", event, cfg.hook_deadline_seconds, where)
        sys.stdout.flush()
        os._exit(0)  # the worker may hold a SQLite wait; do not wait for it
    if result and result[0]:
        sys.stdout.buffer.write(result[0].encode("utf-8"))
        sys.stdout.flush()
    return 0
