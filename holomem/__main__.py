"""holomem — holographic memory for Claude Code and Codex CLI.

    holomem hook user-prompt|session-start --client claude-code|codex [--plugin]   (stdin: the client's hook JSON)
    holomem mcp --client claude-code|codex [--plugin]                              (stdio MCP server)
    holomem install claude-code|codex [--scope user|project] [--dry-run] [--uninstall]
    holomem import claude-memory|codex-memories [--dry-run]
    holomem embed [--seconds N]                                         (search by meaning: vectors now)
    holomem export [--out FILE] [--category C] [--min-trust X] [--limit N]   (the store as Markdown)
    holomem export --journal [--days N] [--out FILE]                    (the task-outcome journal as Markdown)
    holomem status
    holomem bridge endpoint --db PATH                                   (fact bridge: one request on stdin, bytes)
    holomem bridge sync PAIR [--dry-run] | status PAIR | rebind PAIR      (fact bridge: the orchestrator)
    holomem bridge answer PAIR QUESTION CHOICE                          (fact bridge: answer a question of status)
    holomem bridge pair-add PAIR --config FILE                          (fact bridge: a pair from JSON)
    holomem bridge candidates PAIR [--json] | show PAIR [--purpose send|move] | resolve PAIR BATCH ANSWER...
                                                                        (fact bridge: the owner's answers, local)
    holomem bridge setup [--layout 1|2 ...] | check PAIR                (fact bridge: set-up commands; a read-only look)
"""
from __future__ import annotations

import argparse
import os
import sys

from .memory import CLIENTS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="holomem", description="Holographic memory for Claude Code and Codex CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    hook = sub.add_parser("hook", help="run a hook (stdin: the client's JSON)")
    hook.add_argument("event", choices=["user-prompt", "session-start"])
    hook.add_argument("--client", choices=CLIENTS, default="claude-code")
    plugin_help = "run as the Claude Code plugin: stand aside where `holomem install claude-code` is in place"
    hook.add_argument("--plugin", action="store_true", help=plugin_help)
    mcp = sub.add_parser("mcp", help="run the stdio MCP server")
    mcp.add_argument("--client", choices=CLIENTS, default="claude-code")
    mcp.add_argument("--plugin", action="store_true", help=plugin_help)
    inst = sub.add_parser("install", help="add the hooks and the MCP server to a client's settings")
    inst.add_argument("client", choices=CLIENTS)
    inst.add_argument("--scope", choices=["user", "project"], default="user")
    inst.add_argument("--project", default=".", help="the project directory for --scope project")
    inst.add_argument("--dry-run", action="store_true", help="show the change, write nothing")
    inst.add_argument("--uninstall", action="store_true", help="remove what install added")
    inst.add_argument("--claude-cli", help="the claude executable, when it is not on PATH")
    inst.add_argument("--recall", choices=["command", "mcp"], default="command",
                      help="Claude Code: recall by a new process per prompt (command) or by the running MCP server "
                           "(mcp: no Python start per prompt; nothing recalled while the server is not connected)")
    inst.add_argument("--approval", choices=["auto", "writes", "prompt"], default="auto",
                      help="Codex: when its memory tools ask for approval (default: never)")
    imp = sub.add_parser("import", help="copy a client's own memory files into the store, as facts")
    imp.add_argument("source", choices=["claude-memory", "codex-memories"])
    imp.add_argument("--dry-run", action="store_true")
    imp.add_argument("--path", help="read this file or directory instead of the default")
    emb = sub.add_parser("embed", help="make the vectors of search by meaning now (embeddings on)")
    emb.add_argument("--seconds", type=float, default=120.0, help="time to spend at most (default 120)")
    exp = sub.add_parser("export", help="the store as one Markdown page (stdout, or --out FILE), for a review")
    exp.add_argument("--out", help="write the page to this file (UTF-8; an existing file is replaced)")
    exp.add_argument("--category", help="only this category")
    exp.add_argument("--min-trust", type=float, default=0.0, help="only facts trusted at least this much")
    exp.add_argument("--limit", type=int, help="at most this many facts, the most trusted (default: all)")
    exp.add_argument("--journal", action="store_true", help="the task-outcome journal instead of the facts")
    exp.add_argument("--days", type=int, default=30, help="--journal: the attempts of the last N days (1-30)")
    sub.add_parser("status", help="settings, database, facts")
    bridge = sub.add_parser("bridge", help="the fact bridge bridge/1 (docs/bridge.md)")
    bridge_sub = bridge.add_subparsers(dest="bridge_command", required=True)
    endpoint = bridge_sub.add_parser("endpoint", help="answer one request (stdin) about the store at --db (stdout)")
    endpoint.add_argument("--db", required=True, help="the store: its path, never guessed")
    sync = bridge_sub.add_parser("sync", help="one run of a pair (--dry-run: read only, print the plan)")
    sync.add_argument("pair")
    sync.add_argument("--dry-run", action="store_true", help="read only: no lock, no write, the plan printed")
    bridge_sub.add_parser("status", help="a pair's state: frozen, links, pending forgets, questions").add_argument(
        "pair")
    bridge_sub.add_parser("rebind", help="start a new generation of a frozen pair (10.4)").add_argument("pair")
    ans = bridge_sub.add_parser("answer", help="the owner's answer to a question `status` lists (acted on by the "
                                               "next sync)")
    ans.add_argument("pair")
    ans.add_argument("question", type=int, help="the question's number (#N in status)")
    ans.add_argument("choice", help="one of the choices status names for it")
    pair_add = bridge_sub.add_parser("pair-add", help="make a pair from a JSON configuration file")
    pair_add.add_argument("pair")
    pair_add.add_argument("--config", required=True,
                          help='JSON {"directions": ["hermes->holomem"], "stores": [{"label", "side", "role", "path", '
                               '"endpoint"}], "move_after_days": 7}')
    cand = bridge_sub.add_parser("candidates", help="how many facts wait for the owner's decision (no text)")
    cand.add_argument("pair")
    cand.add_argument("--json", action="store_true", help="counts, and the batches as addresses and fingerprints")
    show = bridge_sub.add_parser("show", help="the next batch for the owner: its texts, on stdout (records it)")
    show.add_argument("pair")
    show.add_argument("--purpose", choices=["send", "move"], default="send",
                      help="send: facts that may go to the other side; move: inbox facts that may move on into the "
                           "main store")
    setup = bridge_sub.add_parser("setup", help="print the commands and the pair configuration for this install "
                                                "(writes nothing; asks when --layout is not given)")
    setup.add_argument("--layout", choices=["1", "2"],
                       help="1: Hermes on this computer; 2: Hermes on a server reached by ssh")
    setup.add_argument("--pair", help="the pair's name (default mia)")
    setup.add_argument("--direction", choices=["both", "from-hermes", "to-hermes"], default="both",
                       help="which way facts go (default both: two pairs, <pair>-in and <pair>-out)")
    setup.add_argument("--hermes-home", help="HERMES_HOME of Hermes (on the server for layout 2)")
    setup.add_argument("--hermes-python", help="the Python Hermes runs on, full path")
    setup.add_argument("--hermes-plugin-dir", help="the plugin's folder (default <hermes-home>/plugins/holographic)")
    setup.add_argument("--host", help="layout 2: the ssh host (an alias of ~/.ssh/config)")
    bridge_sub.add_parser("check", help="a pair as it stands: stores, roles, versions, epochs, links, rules "
                                        "(read-only, no fact text)").add_argument("pair")
    exc = bridge_sub.add_parser("exclude", help="the agent keeps facts of a shown batch back on its own (never sends)")
    exc.add_argument("pair")
    exc.add_argument("batch_id")
    exc.add_argument("numbers", nargs="+", type=int, help="the numbers n of the facts kept back")
    undo = bridge_sub.add_parser("undo", help="take back what a batch kept back: the exclusions of the numbers given, "
                                              "or all of them and its never-rule")
    undo.add_argument("pair")
    undo.add_argument("batch_id")
    undo.add_argument("numbers", nargs="*", type=int, help="the numbers n of the facts to take back (default: all)")
    bridge_sub.add_parser("inbox", help="what the pair's inbox holds: number, text, when it arrived (read-only; "
                                        "the texts on stdout)").add_argument("pair")
    fgt = bridge_sub.add_parser("forget", help="forget inbox facts by their numbers; the next sync forgets them on "
                                               "the side they came from")
    fgt.add_argument("pair")
    fgt.add_argument("ids", nargs="+", type=int, help="the numbers `inbox` lists")
    res = bridge_sub.add_parser("resolve", help="the owner's answer to a batch show printed")
    res.add_argument("pair")
    res.add_argument("batch_id")
    res.add_argument("answer", nargs="+",
                     help="all | all_but N [N ...] | none | never entity [NAME] | never category [NAME]")
    args = parser.parse_args(argv)

    for name in ("stdout", "stderr"):  # pythonw (a scheduled run) has neither: what is written goes nowhere
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if args.command not in ("hook", "mcp", "bridge"):  # those write bytes; the rest print notes in any language
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):  # not a text stream that can be reconfigured: leave it
                pass
    if args.command == "hook":
        from .hooks import main as hook_main

        return hook_main(args.event, args.client, sys.stdin.buffer.read(), plugin=args.plugin)
    if args.command == "mcp":
        from .mcp_server import serve

        return serve(args.client, plugin=args.plugin)
    if args.command == "install":
        from .install import main as install_main

        return install_main(args)
    if args.command == "import":
        from .importers import main as import_main

        return import_main(args)
    if args.command == "export":
        from .export import main as export_main

        return export_main(args)
    if args.command == "bridge" and args.bridge_command == "endpoint":
        from .bridge.endpoint import main as endpoint_main

        return endpoint_main(args.db)
    if args.command == "bridge":
        from .bridge.orchestrator import main as bridge_main

        return bridge_main(args)
    if args.command == "embed":
        from .embed import main as embed_main

        return embed_main(args)
    from .status import main as status_main

    return status_main()


if __name__ == "__main__":
    sys.exit(main())
