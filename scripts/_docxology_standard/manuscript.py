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

import yaml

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
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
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
    except (OSError, ValueError, yaml.YAMLError) as error:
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
