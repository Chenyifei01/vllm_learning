#!/usr/bin/env python3
"""Check per-call ACL Graph counters for ONE isolated sequence, offline.

Read an exact pytest node from a serial, verbose live log with --node.
Without --node, the input must be a JSON list of per-call counter dictionaries.
This verifies event counts only. Numerical results, guards and state need separate checks.
"""

import argparse
import json
import re
import sys
from pathlib import Path

KEYS = ("acl_graph_capture", "acl_graph_replay", "fx_run_eagerly")
MARKER = "NPU graph events:"
MODES = ("capture", "capture-replay", "reuse", "replay")
STATUS = r"(?:PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS|RERUN)\b"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique_fields(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj), "duplicate event field")
    return obj


def read_node(text, node):
    lines = re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines()
    check(re.fullmatch(r"\S+\.py::.+", node), "use the full pytest node ID")
    check(sum(" test session starts " in s for s in lines) <= 1, "multiple pytest sessions")
    # Summary sections can repeat node IDs. They cannot begin another test.
    starts = []
    summary = False
    for i, line in enumerate(lines):
        line = line.strip()
        check(not re.match(r"^\[gw\d+\]", line), "interleaved worker log")
        if re.match(r"^=+ (?!test session starts)", line):
            summary = True
        if re.match(r"^(?:ERROR|FAILED|RERUN)\s+" + re.escape(node) + r"(?:\s|$)", line):
            raise ValueError("failed, retried or errored node")
        if not summary and (line == node or re.match(re.escape(node) + r"\s+" + STATUS, line)):
            starts.append(i)
    check(len(starts) == 1, "need one exact pytest node heading in a serial -vv log")
    calls = []
    in_call = False
    passed = False
    for line in lines[starts[0] + 1 :]:
        line = line.strip()
        if re.match(r"^\S+\.py::|^=+ ", line):
            break
        if re.match(r"^-+ live log ", line):
            in_call = "live log call " in line
        if re.match(STATUS, line):
            check(
                not passed and re.fullmatch(r"PASSED(?:\s+\[\s*\d+%\])?", line),
                "failed or ambiguous test/teardown outcome",
            )
            passed = True
            continue
        if MARKER in line:
            check(in_call and not passed, "event outside live log call, ambiguous attribution")
            payload = line.split(MARKER, 1)[1].strip()
            # The repo logs a Python dict of three integer counts. Never execute log text.
            payload = re.sub(r"'([a-z_]+)'(?=\s*:)", r'"\1"', payload)
            calls.append(json.loads(payload, object_pairs_hook=unique_fields))
    check(passed, "node has no unambiguous PASSED line, check the first exception")
    return calls


def inspect(calls, expected):
    check(isinstance(calls, list), "expected an array of individual calls")
    check(len(calls) == len(expected), f"got {len(calls)} calls, expected {len(expected)}")
    check(expected[0] in ("capture", "capture-replay"), "start the sequence at a known capture")
    failures = []
    for i, (record, mode) in enumerate(zip(calls, expected), 1):
        check(isinstance(record, dict) and set(record) == set(KEYS), f"call {i}: need exactly {KEYS}")
        check(all(type(v) is int and v >= 0 for v in record.values()), f"call {i}: invalid counter")
        capture, replay, eager = (record[k] for k in KEYS)
        ok = {
            "capture": capture > 0,
            "capture-replay": capture > 0 and replay > 0,
            "reuse": replay > 0 and capture == 0,
            "replay": replay > 0,
        }[mode]
        if eager:
            failures.append(f"call {i}: eager fallback")
        if not ok:
            failures.append(f"call {i}: expected {mode}, capture={capture}, replay={replay}")
    return failures


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path)
    p.add_argument("--node", help="full pytest node ID, including parameters")
    p.add_argument(
        "--expect",
        nargs="+",
        choices=MODES,
        required=True,
        help="one per call, e.g. capture reuse reuse. Eager fallback always fails",
    )
    args = p.parse_args()
    try:
        text = args.file.read_text(encoding="utf-8")
        if args.node is not None:
            calls = read_node(text, args.node)
        else:
            calls = json.loads(text, object_pairs_hook=unique_fields)
        failures = inspect(calls, args.expect)
    except (OSError, ValueError, RecursionError) as error:
        p.error(str(error))
    print(json.dumps(dict(node=args.node, expected=args.expect, calls=calls, failures=failures)))
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
