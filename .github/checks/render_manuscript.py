#!/usr/bin/env python3
# ruff: noqa
# mypy: ignore-errors
"""Validate and render docs/manuscript/ to Markdown, HTML, and (when available) PDF."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".github" / "checks"))

from _docxology_standard.manuscript import (  # noqa: E402
    check_manuscript,
    render_manuscript,
    validate_manuscript,
)


def _print(checks: list[dict[str, str]]) -> int:
    failed = 0
    for item in checks:
        mark = {"pass": "PASS", "fail": "FAIL", "warn": "WARN"}.get(item["status"], item["status"].upper())
        if item["status"] == "fail":
            failed += 1
        print(f"[{mark}] {item['check']}: {item['detail']}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--formats", default="md,html,pdf", help="comma-separated subset of md,html,pdf")
    parser.add_argument("--check", action="store_true", help="validate and verify existing render manifest")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)

    if args.validate_only:
        return _print(validate_manuscript(args.root))
    if args.check:
        return _print(check_manuscript(args.root, args.output_dir))

    formats = tuple(item.strip() for item in args.formats.split(",") if item.strip())
    try:
        manifest = render_manuscript(args.root, args.output_dir, formats=formats)
    except (ValueError, RuntimeError) as error:
        print(f"manuscript render failed: {error}", file=sys.stderr)
        return 2
    outputs = manifest["outputs"]
    print(f"rendered {manifest['title']} v{manifest['version']} -> {manifest['formats']}")
    for name, digest in sorted(outputs.items()):  # type: ignore[union-attr]
        print(f"  {name}: {digest}")
    if manifest.get("skipped"):
        print(f"  skipped: {', '.join(manifest['skipped'])}")  # type: ignore[union-attr]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
