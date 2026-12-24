"""Regression tests for repository validation in update_all_repos.py."""

import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from git import Repo

from src.config import config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "update_all_repos",
        REPO_ROOT / "scripts" / "update_all_repos.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_repos_with_supported_and_docs_only_content_are_valid(tmp_path):
    script = _load_script()
    all_repos = tmp_path / config.repos_dir / "all_repos"

    scala_repo = all_repos / "scala-repo"
    scala_repo.mkdir(parents=True)
    (scala_repo / "Main.scala").write_text("object Main", encoding="utf-8")
    Repo.init(scala_repo)

    docs_repo = all_repos / "docs-only"
    docs_repo.mkdir(parents=True)
    (docs_repo / "README.md").write_text("# Docs", encoding="utf-8")
    Repo.init(docs_repo)

    result = asyncio.run(
        script.validate_all_repositories(SimpleNamespace(base_dir=tmp_path))
    )

    assert result["valid_count"] == 2
    assert result["invalid_count"] == 0
    assert result["no_code_count"] == 1
    assert any("docs-only" in warning for warning in result["warnings"])


def test_directory_without_git_checkout_is_invalid(tmp_path):
    script = _load_script()
    all_repos = tmp_path / config.repos_dir / "all_repos"

    broken_repo = all_repos / "broken-repo"
    broken_repo.mkdir(parents=True)
    (broken_repo / "main.py").write_text("print('hi')\n", encoding="utf-8")

    result = asyncio.run(
        script.validate_all_repositories(SimpleNamespace(base_dir=tmp_path))
    )

    assert result["valid_count"] == 0
    assert result["invalid_count"] == 1
    assert "invalid git repository" in result["invalid_repos"][0]["errors"][0].lower()
