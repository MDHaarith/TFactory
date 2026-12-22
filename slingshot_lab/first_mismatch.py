#!/usr/bin/env python3
"""Extract the first DF2_DIVERGENCE record and its last 3 DF2_ROUND/DF2_WIDTH lines as JSON."""

from collections import deque
import json
import re
import sys

KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]*)")


def parse_value(key: str, raw: str):
    if key == "proposals":
        return [int(x) for x in raw.split(",") if x]
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse_kv(text: str) -> dict:
    return {k: parse_value(k, v) for k, v in KV_RE.findall(text)}


def extract(stream) -> dict:
    rounds = deque(maxlen=3)
    widths = deque(maxlen=3)

    for raw_line in stream:
        line = raw_line.strip()
        if "DF2_DIVERGENCE" in line:
            tail = line.split("DF2_DIVERGENCE", 1)[1]
            return {
                "divergence": parse_kv(tail),
                "preceding_rounds": list(rounds),
                "preceding_widths": list(widths),
            }
        if "DF2_ROUND" in line:
            rounds.append(line)
        elif "DF2_WIDTH" in line:
            widths.append(line)

    raise ValueError("No DF2_DIVERGENCE line found in input.")


def main() -> int:
    if len(sys.argv) > 2 or (len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help")):
        sys.stderr.write("Usage: first_mismatch.py [log_path|-]\n")
        return 0 if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help") else 2

    try:
        if len(sys.argv) == 2 and sys.argv[1] != "-":
            with open(sys.argv[1], "r", encoding="utf-8") as f:
                result = extract(f)
        else:
            result = extract(sys.stdin)
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
