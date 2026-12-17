"""JSON CLI for Workbench annotation operations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from workbench.control import call_operation, describe_operations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("actions", help="List operations and their parameters as JSON")
    call = subparsers.add_parser("call", help="Call an operation with JSON keyword arguments")
    call.add_argument("operation")
    call.add_argument("--input", help="UTF-8 JSON argument file; '-' reads stdin; default: {}")
    args = parser.parse_args(argv)
    try:
        if args.command == "actions":
            result = describe_operations()
        else:
            arguments = {}
            if args.input:
                source = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8-sig")
                arguments = json.loads(source)
            result = call_operation(args.operation, arguments)
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
