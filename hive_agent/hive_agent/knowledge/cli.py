"""hive-agent: the knowledge CLI (Phase A3). Read-only over the car repos; it writes only knowledge/index/<id>.json.

    hive-agent [--root DIR] index <robot_id> | --all [--profile P]     build from knowledge/cache (refuses a checkout
                                                                       that is missing, dirty or not at the fleet pin)
    hive-agent [--root DIR] facts <robot_id> [--grep RE] [--profile P] the facts table: key, value, class, source, method
    hive-agent [--root DIR] ask <robot_id> "<question>" [-k N] [--facts N] [--profile P]
                                                                       top-k chunks of each repo (car repo first,
                                                                       one BM25 ranking) with repo:path:lines, then
                                                                       the matching facts with repo:path:line
The profile is --profile, else HIVE_FLEET (environment, then .env); never guessed. The root is --root, else
$HIVE_AGENT_ROOT, else the working directory when it holds fleet.laptop.yaml, else this source tree.
facts / ask refuse a missing or stale index. Exit status: 0 ok, 1 refused, 2 usage error.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

from . import index as kindex
from . import search as ksearch
from .errors import KnowledgeError

EXCERPT_LINES = 14


def _positive(text):
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text!r}")
    return value


def _regex(text):
    try:
        return re.compile(text)
    except re.error as exc:
        raise argparse.ArgumentTypeError(f"bad regular expression {text!r}: {exc}") from exc


def _parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--profile", choices=kindex.PROFILES, help="fleet profile (default: HIVE_FLEET)")
    parser = argparse.ArgumentParser(prog="hive-agent", description="Car-code knowledge: index, facts, ask.")
    parser.add_argument("--root", help="the agent repo (default: $HIVE_AGENT_ROOT, the working directory, the "
                                       "source tree)")
    sub = parser.add_subparsers(dest="command", required=True)
    idx = sub.add_parser("index", parents=[common], help="build knowledge/index/<robot_id>.json from the cache")
    idx.add_argument("robot_id", nargs="?")
    idx.add_argument("--all", action="store_true", help="every robot of the profile's fleet file")
    facts = sub.add_parser("facts", parents=[common], help="print the facts table of a robot's index")
    facts.add_argument("robot_id")
    facts.add_argument("--grep", type=_regex, help="only facts whose key matches this regular expression")
    ask = sub.add_parser("ask", parents=[common], help="search a robot's index: cited chunks, then facts")
    ask.add_argument("robot_id")
    ask.add_argument("question")
    ask.add_argument("-k", type=_positive, default=5, help="chunks to show (default 5)")
    ask.add_argument("--facts", type=_positive, default=8, help="facts to show (default 8)")
    return parser


def _default_root(environ):
    if environ.get("HIVE_AGENT_ROOT"):
        return Path(environ["HIVE_AGENT_ROOT"])
    cwd = Path.cwd()
    if (cwd / "fleet.laptop.yaml").is_file():
        return cwd
    tree = Path(__file__).resolve().parents[3]
    if (tree / "fleet.laptop.yaml").is_file():
        return tree
    raise KnowledgeError("cannot find the agent repo: pass --root or set HIVE_AGENT_ROOT")


def cite(source):
    lines = (str(source["line_start"]) if source["line_start"] == source["line_end"]
             else f"{source['line_start']}-{source['line_end']}")
    return f"{source['repo']}:{source['path']}:{lines}"


def show_value(value):
    """One-line text of a value: strings with escapes (a newline shows as \\n), the rest as compact JSON."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)[1:-1]
    return json.dumps(value, separators=(",", ":"))


def _cmd_index(args, root, profile, out):
    if bool(args.robot_id) == bool(args.all):
        raise _Usage("index takes one robot id or --all")
    ids = kindex.fleet_robot_ids(root, profile) if args.all else [kindex.check_robot_id(args.robot_id)]
    docs = [kindex.build_index(root, rid, profile) for rid in ids]  # build all first: a refusal writes nothing
    for doc in docs:
        path = kindex.write_index(root, doc)
        repos = ", ".join(f"{r['name']}@{r['commit'][:12]} ({r['role']})" for r in doc["repos"]) or "no repo"
        out.append(f"indexed {doc['robot_id']}: {len(doc['facts'])} facts, {len(doc['chunks'])} chunks from {repos} "
                   f"-> {path}")
        out += [f"gap {doc['robot_id']}: {g}" for g in doc["gaps"]]


def _cmd_facts(args, root, profile, out):
    doc = kindex.load_index(root, args.robot_id, profile)
    facts = [f for f in doc["facts"] if args.grep is None or args.grep.search(f["key"])]
    rows = [("KEY", "VALUE", "CLASS", "SOURCE", "METHOD")]
    rows += [(f["key"], show_value(f["value"]), f["class"], cite(f["source"]), f["source"]["method"]) for f in facts]
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    out += ["  ".join(c.ljust(w) for c, w in zip(r[:4], widths)) + "  " + r[4] for r in rows]
    repos = ", ".join(f"{r['name']}@{r['commit'][:12]}" for r in doc["repos"]) or "no repo"
    out.append(f"{len(facts)} of {len(doc['facts'])} facts of {args.robot_id} ({repos}; built {doc['built_at']})")


def _cmd_ask(args, root, profile, out):
    doc = kindex.load_index(root, args.robot_id, profile)
    ranked = ksearch.rank_chunks(doc, args.question, len(doc["chunks"]))  # one ranking, shown per repo
    facts = ksearch.rank_facts(doc, args.question, args.facts)
    repos = ", ".join(f"{r['name']}@{r['commit'][:12]}" for r in doc["repos"]) or "no repo"
    out.append(f"ask {args.robot_id}: {args.question!r} (index {repos}, built {doc['built_at']})")
    if not ranked:
        out.append("chunks: none matched")
    n = 0
    order = sorted(doc["repos"], key=lambda r: kindex.ROLES.index(r["role"]))  # the car's own code first
    for repo in order:
        hits = [c for c in ranked if c["repo"] == repo["name"]][:args.k]
        if not hits:
            continue
        total = sum(1 for c in doc["chunks"] if c["repo"] == repo["name"])
        out.append(f"chunks of {repo['name']} ({repo['role']}): top {len(hits)} of {total} (BM25, one ranking "
                   f"over all {len(doc['chunks'])})")
        for c in hits:
            n += 1
            what = f"{c['kind']} {c['symbol']}" if c["symbol"] else c["kind"]
            out.append(f"[{n}] score {c['score']:.3f}  {c['repo']}:{c['path']}:{c['lines'][0]}-{c['lines'][1]}  "
                       f"({what})")
            text = c["text"].split("\n")
            out += [f"    {c['lines'][0] + i:>4} | {line}" for i, line in enumerate(text[:EXCERPT_LINES])]
            if len(text) > EXCERPT_LINES:
                out.append(f"         ... {len(text) - EXCERPT_LINES} more lines")
    out.append(f"facts: top {len(facts)} of {len(doc['facts'])} (BM25)" if facts else "facts: none matched")
    for f in facts:
        out.append(f"  {f['key']} = {show_value(f['value'])}  ({f['class']}, {cite(f['source'])}, "
                   f"{f['source']['method']}, score {f['score']:.3f})")
        if f.get("note"):
            out.append(f"      note: {f['note']}")
    out += [f"gap: {g}" for g in doc["gaps"]]


class _Usage(Exception):
    pass


COMMANDS = {"index": _cmd_index, "facts": _cmd_facts, "ask": _cmd_ask}


def _teach_argv(argv):
    """The argv for `hive-agent teach` (hive_agent/teach/cli.py) when argv is a teach command, else None."""
    if argv[:1] == ["teach"]:
        return argv[1:]
    if argv[:1] == ["--root"] and argv[2:3] == ["teach"]:
        return argv[:2] + argv[3:]
    return None


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    argv = sys.argv[1:] if argv is None else list(argv)
    teach_argv = _teach_argv(argv)
    if teach_argv is not None:
        from hive_agent.teach import cli as teach_cli
        return teach_cli.main(teach_argv, environ=environ)
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    out = []
    try:
        root = Path(args.root) if args.root else _default_root(environ)
        profile = args.profile or kindex.resolve_profile(environ, root)
        COMMANDS[args.command](args, root, profile, out)
    except _Usage as exc:
        parser.print_usage(sys.stderr)
        print(f"hive-agent: {exc}", file=sys.stderr)
        return 2
    except KnowledgeError as exc:
        print(f"hive-agent: {exc}", file=sys.stderr)
        return 1
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
