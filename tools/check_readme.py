#!/usr/bin/env python3
"""Fail if the README or docs/results.md tables differ from the JSON results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mgems.report import (  # noqa: E402
    BREAKDOWN_TABLE_END,
    BREAKDOWN_TABLE_START,
    RESULTS_TABLE_END,
    RESULTS_TABLE_START,
    TABLE_END,
    TABLE_START,
    format_breakdown_table,
    format_results_table,
    format_short_table,
)


def _extract(text: str, start: str, end: str, label: str) -> str | None:
    if start not in text or end not in text:
        print(f"ERROR: {label} is missing table markers {start} / {end}", file=sys.stderr)
        return None
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def main() -> int:
    json_path = ROOT / "results" / "benchmark_2019.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    expected_short = format_short_table(payload["results"])
    block = _extract(readme, TABLE_START, TABLE_END, "README.md")
    if block is None:
        return 1
    if block != expected_short.strip():
        print(
            "ERROR: README short table does not match results/benchmark_2019.json",
            file=sys.stderr,
        )
        print("--- README block ---")
        print(block)
        print("--- expected ---")
        print(expected_short)
        return 1

    results_path = ROOT / "docs" / "results.md"
    if not results_path.is_file():
        print("ERROR: docs/results.md is missing", file=sys.stderr)
        return 1
    results_doc = results_path.read_text(encoding="utf-8")
    expected_full = format_results_table(payload["results"])
    full_block = _extract(results_doc, RESULTS_TABLE_START, RESULTS_TABLE_END, "docs/results.md")
    if full_block is None:
        return 1
    if full_block != expected_full.strip():
        print("ERROR: docs/results.md full table does not match results JSON", file=sys.stderr)
        print("--- docs block ---")
        print(full_block)
        print("--- expected ---")
        print(expected_full)
        return 1

    expected_breakdown = format_breakdown_table(payload)
    breakdown_block = _extract(
        results_doc, BREAKDOWN_TABLE_START, BREAKDOWN_TABLE_END, "docs/results.md breakdown"
    )
    if breakdown_block is None:
        return 1
    if breakdown_block != expected_breakdown.strip():
        print("ERROR: docs/results.md breakdown table does not match results JSON", file=sys.stderr)
        print("--- docs block ---")
        print(breakdown_block)
        print("--- expected ---")
        print(expected_breakdown)
        return 1

    print("README short table and docs/results.md tables match results/benchmark_2019.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
