# ruff: noqa
# mypy: ignore-errors
"""Manuscript validation and deterministic rendering for docxology repositories.

A public docxology repository keeps its manuscript sources under
``docs/manuscript/`` with:

* ``config.yaml`` declaring ``paper.title``, ``paper.version``, ``authors``,
  ``files`` (ordered Markdown sections), and ``publication``;
* ``references.bib`` in BibTeX format;
* ``README.md`` describing the manuscript build;
* every Markdown section listed in ``files``, non-empty and inside
  ``docs/manuscript/``.

``render_manuscript`` writes Markdown, standalone HTML, and (when Pandoc and
XeLaTeX are available) a PDF to ``output/manuscript/`` plus a deterministic
``render_manifest.json`` recording source and output SHA-256 digests.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

try:
    import yaml
except ImportError:  # lightweight stdlib-only fallback for minimal manuscript validation
    yaml = None  # type: ignore[assignment]

MANUSCRIPT_DIR = Path("docs/manuscript")
DEFAULT_OUTPUT_DIR = Path("output/manuscript")
RENDER_SCHEMA = "docxology-manuscript-render/2"
SOURCE_DATE_EPOCH = "1798156800"  # 2026-12-25T00:00:00Z, fixed for reproducible PDF dates
_PLACEHOLDER = re.compile(r"\{\{[^{}]+\}\}|<<[A-Z][A-Z0-9_]+>>")


def _check(name: str, level: str, ok: bool, detail: str) -> dict[str, str]:
    status = "pass" if ok else ("fail" if level == "required" else "warn")
    return {"check": name, "level": level, "status": status, "detail": detail}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manuscript_dir(root: Path) -> Path:
    """Return the canonical manuscript directory for *root*."""
    return Path(root).resolve() / MANUSCRIPT_DIR


def load_config(root: Path) -> dict[str, object]:
    """Load ``docs/manuscript/config.yaml`` and return its mapping."""
    config_path = manuscript_dir(root) / "config.yaml"
    text = config_path.read_text(encoding="utf-8")
    if yaml is not None:
        data = yaml.safe_load(text)
    else:
        data = minimal_yaml_load(text)
    if not isinstance(data, dict):
        raise ValueError("docs/manuscript/config.yaml must contain a mapping")
    return data


def _listed_files(root: Path, config: dict[str, object]) -> tuple[list[str], list[str]]:
    files_value = config.get("files")
    names: list[str] = []
    errors: list[str] = []
    if not isinstance(files_value, list) or not files_value:
        return [], ["config.yaml: files must be a non-empty list"]
    base = manuscript_dir(root).resolve()
    for item in files_value:
        if not isinstance(item, str) or not item.strip():
            errors.append(f"config.yaml: invalid file entry {item!r}")
            continue
        candidate = (base / item).resolve()
        if not candidate.is_relative_to(base):
            errors.append(f"config.yaml: file escapes docs/manuscript/: {item}")
            continue
        names.append(item)
    return names, errors


def validate_manuscript(root: Path) -> list[dict[str, str]]:
    """Validate the manuscript layout and sources; return check records."""
    root = Path(root).resolve()
    base = manuscript_dir(root)
    checks: list[dict[str, str]] = []
    checks.append(_check("manuscript.dir", "required", base.is_dir(), str(MANUSCRIPT_DIR)))
    config_path = base / "config.yaml"
    checks.append(_check("manuscript.config", "required", config_path.is_file(), str(MANUSCRIPT_DIR / "config.yaml")))
    checks.append(
        _check("manuscript.readme", "required", (base / "README.md").is_file(), str(MANUSCRIPT_DIR / "README.md"))
    )
    bib = base / "references.bib"
    checks.append(
        _check(
            "manuscript.references",
            "required",
            bib.is_file() and bib.stat().st_size > 0,
            str(MANUSCRIPT_DIR / "references.bib"),
        )
    )
    if not config_path.is_file():
        return checks
    try:
        config = load_config(root)
    except Exception as error:
        checks.append(_check("manuscript.config.parse", "required", False, f"cannot parse config.yaml: {error}"))
        return checks

    paper = config.get("paper")
    paper = paper if isinstance(paper, dict) else {}
    title = paper.get("title")
    paper_version = paper.get("version")
    checks.append(_check("manuscript.title", "required", isinstance(title, str) and bool(title.strip()), repr(title)))
    checks.append(
        _check(
            "manuscript.version",
            "required",
            isinstance(paper_version, str) and bool(paper_version.strip()),
            repr(paper_version),
        )
    )
    authors = config.get("authors")
    authors_ok = (
        isinstance(authors, list)
        and len(authors) > 0
        and all(isinstance(a, dict) and (a.get("name") or a.get("family-names") or a.get("family")) for a in authors)
    )
    checks.append(_check("manuscript.authors", "required", authors_ok, f"{len(authors) if isinstance(authors, list) else 0} author(s)"))
    publication = config.get("publication")
    checks.append(
        _check(
            "manuscript.publication",
            "recommended",
            isinstance(publication, dict) and bool(publication),
            "config.yaml publication block",
        )
    )

    names, errors = _listed_files(root, config)
    checks.append(_check("manuscript.files", "required", not errors and bool(names), "; ".join(errors) or f"{len(names)} sections"))
    missing: list[str] = []
    placeholders: list[str] = []
    for name in names:
        candidate = base / name
        if not candidate.is_file() or candidate.stat().st_size == 0:
            missing.append(name)
            continue
        text = candidate.read_text(encoding="utf-8", errors="replace")
        if _PLACEHOLDER.search(text):
            placeholders.append(name)
    checks.append(_check("manuscript.files.exist", "required", not missing, ", ".join(missing) or "all present and non-empty"))
    checks.append(
        _check("manuscript.placeholders", "required", not placeholders, ", ".join(placeholders) or "no unresolved placeholders")
    )
    checks.append(
        _check(
            "manuscript.figures",
            "recommended",
            (base / "figures").is_dir(),
            str(MANUSCRIPT_DIR / "figures"),
        )
    )
    return checks


def _pandoc() -> str | None:
    return shutil.which("pandoc")


def _xelatex() -> str | None:
    return shutil.which("xelatex")


def _fallback_html(markdown: str, title: str) -> str:
    body: list[str] = []
    in_list = False
    for block in re.split(r"\n\s*\n", markdown.strip()):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", lines[0])
        if heading and len(lines) == 1:
            if in_list:
                body.append("</ul>")
                in_list = False
            level = len(heading.group(1))
            body.append(f"<h{level}>{html.escape(heading.group(2))}</h{level}>")
            continue
        if all(line.startswith(("- ", "* ")) for line in lines):
            if not in_list:
                body.append("<ul>")
                in_list = True
            for line in lines:
                body.append(f"<li>{html.escape(line[2:])}</li>")
            continue
        if in_list:
            body.append("</ul>")
            in_list = False
        body.append("<p>" + html.escape(" ".join(lines)) + "</p>")
    if in_list:
        body.append("</ul>")
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{html.escape(title)}</title>\n"
        "<style>body{max-width:52rem;margin:2rem auto;padding:0 1.25rem;font:16px/1.55 system-ui,sans-serif;}"
        "code,pre{font-family:ui-monospace,monospace;}</style>\n</head>\n<body>\n"
        + "\n".join(body)
        + "\n</body>\n</html>\n"
    )


def _run_checked(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    completed = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}\n{completed.stderr[-2000:]}")


def render_manuscript(
    root: Path,
    output_dir: Path | None = None,
    formats: tuple[str, ...] = ("md", "html", "pdf"),
) -> dict[str, object]:
    """Validate and render the manuscript; return the render manifest."""
    root = Path(root).resolve()
    checks = validate_manuscript(root)
    failures = [c for c in checks if c["status"] == "fail"]
    if failures:
        raise ValueError("manuscript validation failed: " + "; ".join(c["check"] for c in failures))

    config = load_config(root)
    base = manuscript_dir(root)
    names, _ = _listed_files(root, config)
    paper = config["paper"]  # type: ignore[index]
    title = str(paper["title"])
    version = str(paper["version"])

    out = (Path(output_dir) if output_dir else root / DEFAULT_OUTPUT_DIR).resolve()
    out.mkdir(parents=True, exist_ok=True)
    combined = "\n\n".join((base / name).read_text(encoding="utf-8").strip() for name in names) + "\n"
    combined_path = out / "_combined_manuscript.md"
    combined_path.write_text(combined, encoding="utf-8")

    env = dict(os.environ)
    env["SOURCE_DATE_EPOCH"] = SOURCE_DATE_EPOCH
    renderers: dict[str, str] = {"md": "builtin-concat"}
    outputs: dict[str, str] = {"_combined_manuscript.md": _sha256(combined_path)}
    skipped: list[str] = []
    requested = tuple(formats)

    if "html" in requested:
        html_path = out / "manuscript.html"
        pandoc = _pandoc()
        if pandoc:
            header_path = out / ".manuscript-header.html"
            header_path.write_text(
                "<style>\nbody{max-width:52rem;margin:2rem auto;padding:0 1.25rem;font:16px/1.55 system-ui,sans-serif;}\n"
                "pre,code{font-family:ui-monospace,monospace;}table{border-collapse:collapse;}\n"
                "td,th{padding:.25rem .5rem;border:1px solid #999;}\n</style>\n",
                encoding="utf-8",
            )
            _run_checked(
                [pandoc, str(combined_path), "-f", "markdown", "-t", "html5", "--standalone", "-H", str(header_path), "-o", str(html_path)],
                cwd=out,
                env=env,
            )
            header_path.unlink(missing_ok=True)
            renderers["html"] = "pandoc"
        else:
            html_path.write_text(_fallback_html(combined, title), encoding="utf-8")
            renderers["html"] = "builtin-html"
        outputs["manuscript.html"] = _sha256(html_path)

    if "pdf" in requested:
        pdf_path = out / "manuscript.pdf"
        pandoc, xelatex = _pandoc(), _xelatex()
        if pandoc and xelatex:
            _run_checked(
                [
                    pandoc,
                    str(combined_path),
                    "-f",
                    "markdown",
                    "-o",
                    str(pdf_path),
                    "--pdf-engine=xelatex",
                    "-V",
                    "geometry:margin=1in",
                    "-V",
                    "fontsize=11pt",
                    "--metadata",
                    f"title={title}",
                ],
                cwd=out,
                env=env,
            )
            outputs["manuscript.pdf"] = _sha256(pdf_path)
            renderers["pdf"] = "pandoc+xelatex"
        else:
            skipped.append("pdf")

    manifest: dict[str, object] = {
        "schema": RENDER_SCHEMA,
        "title": title,
        "version": version,
        "sources": {name: _sha256(base / name) for name in names},
        "bibliography": _sha256(base / "references.bib"),
        "config": _sha256(base / "config.yaml"),
        "outputs": outputs,
        "formats": list(requested),
        "renderers": renderers,
        "skipped": skipped,
    }
    (out / "render_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def check_manuscript(root: Path, output_dir: Path | None = None) -> list[dict[str, str]]:
    """Validate sources and verify the rendered output against its manifest."""
    root = Path(root).resolve()
    checks = validate_manuscript(root)
    out = (Path(output_dir) if output_dir else root / DEFAULT_OUTPUT_DIR).resolve()
    manifest_path = out / "render_manifest.json"
    if not manifest_path.is_file():
        checks.append(_check("manuscript.render.manifest", "required", False, f"missing {manifest_path} (render first)"))
        return checks
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        checks.append(_check("manuscript.render.manifest", "required", False, f"invalid manifest: {error}"))
        return checks
    base = manuscript_dir(root)
    sources = manifest.get("sources") or {}
    stale = [name for name, digest in sources.items() if not (base / name).is_file() or _sha256(base / name) != digest]
    checks.append(_check("manuscript.render.sources", "required", not stale, ", ".join(stale) or "sources match manifest"))
    outputs = manifest.get("outputs") or {}
    bad = [name for name, digest in outputs.items() if not (out / name).is_file() or _sha256(out / name) != digest]
    checks.append(_check("manuscript.render.outputs", "required", not bad, ", ".join(bad) or "outputs match manifest"))
    return checks


import re


def _strip_comment(line: str) -> str:
    in_single = in_double = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            if i == 0 or line[i - 1] != "\\":
                in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (i == 0 or line[i - 1].isspace()):
            return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _scalar(raw: str) -> object:
    s = raw.strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        inner = s[1:-1]
        if s[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
        else:
            inner = inner.replace("''", "'")
        return inner
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        parts, buf, quote, depth = [], [], "", 0
        for ch in inner:
            if quote:
                buf.append(ch)
                if ch == quote:
                    quote = ""
            elif ch in "'\"":
                quote = ch
                buf.append(ch)
            elif ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                parts.append(_scalar("".join(buf)))
                buf = []
            else:
                buf.append(ch)
        if buf:
            parts.append(_scalar("".join(buf)))
        return parts
    if s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _parse_block(raw_lines: list[tuple[int, str]], index: int, indent: int) -> tuple[object, int]:
    # collect lines belonging to block at this indent
    result: object = None
    first = True
    while index < len(raw_lines):
        ind, content = raw_lines[index]
        if ind < indent:
            break
        if ind > indent:
            # unexpected deeper line; skip
            index += 1
            continue
        if isinstance(result, list) and not (content.startswith("- ") or content == "-"):
            break
        if content.startswith("- ") or content == "-":
            if first:
                result = []
                first = False
            item_text = content[1:].strip()
            index += 1
            if not item_text:
                child, index = _parse_block(raw_lines, index, _next_indent(raw_lines, index, indent))
                result.append(child)  # type: ignore[union-attr]
            elif ":" in item_text and not item_text.startswith(("'", '"', "[", "{")):
                key, _, val = item_text.partition(":")
                item: dict[str, object] = {}
                if val.strip():
                    item[key.strip()] = _scalar(val)
                else:
                    child_indent = _next_indent(raw_lines, index, indent)
                    if index < len(raw_lines) and raw_lines[index][0] > indent:
                        child, index = _parse_block(raw_lines, index, child_indent)
                        item[key.strip()] = child
                    else:
                        item[key.strip()] = None
                # absorb following lines with indent > current into same mapping item
                while index < len(raw_lines) and raw_lines[index][0] > indent:
                    child_ind, child_content = raw_lines[index]
                    if child_content.startswith("- "):
                        break
                    k, _, v = child_content.partition(":")
                    index += 1
                    if v.strip():
                        item[k.strip()] = _scalar(v)
                    else:
                        if index < len(raw_lines) and raw_lines[index][0] > child_ind:
                            child, index = _parse_block(raw_lines, index, raw_lines[index][0])
                            item[k.strip()] = child
                        else:
                            item[k.strip()] = None
                result.append(item)  # type: ignore[union-attr]
            else:
                result.append(_scalar(item_text))  # type: ignore[union-attr]
            continue
        # mapping entry
        if first:
            result = {}
            first = False
        if not isinstance(result, dict):
            break
        key, sep, val = content.partition(":")
        if not sep:
            index += 1
            continue
        key = key.strip().strip("'\"")
        v = val.strip()
        index += 1
        if v in ("|", ">", "|-", ">-", "|+", ">+"):
            block_indent = _next_indent(raw_lines, index, indent)
            chunks = []
            while index < len(raw_lines) and raw_lines[index][0] > indent:
                chunks.append(raw_lines[index][1])
                index += 1
            joined = ("\n" if v.startswith("|") else " ").join(chunks)
            result[key] = joined
        elif v:
            result[key] = _scalar(v)
        else:
            if index < len(raw_lines) and (
                raw_lines[index][0] > indent
                or (raw_lines[index][0] == indent and (raw_lines[index][1].startswith("- ") or raw_lines[index][1] == "-"))
            ):
                child, index = _parse_block(raw_lines, index, raw_lines[index][0])
                result[key] = child
            else:
                result[key] = None
    return result if result is not None else {}, index


def _next_indent(lines: list[tuple[int, str]], index: int, current: int) -> int:
    if index < len(lines) and lines[index][0] > current:
        return lines[index][0]
    return current + 2


def minimal_yaml_load(text: str) -> object:
    raw_lines: list[tuple[int, str]] = []
    for line in text.splitlines():
        stripped = _strip_comment(line)
        if not stripped.strip():
            continue
        if stripped.lstrip().startswith("---") or stripped.lstrip().startswith("%YAML"):
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        raw_lines.append((indent, stripped.strip()))
    if not raw_lines:
        return None
    value, _ = _parse_block(raw_lines, 0, raw_lines[0][0])
    return value
