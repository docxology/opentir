"""Regression tests for fast-path repository organization and cleanup."""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

from src.github_client import GitHubClient
from src.repo_manager import RepositoryManager
from src.utils import RepositoryInfo


def _make_repo_info(name: str, stars: int = 0, archived: bool = False) -> RepositoryInfo:
    now = datetime.now()
    return RepositoryInfo(
        name=name,
        full_name=f"palantir/{name}",
        description="Test repository",
        url=f"https://github.com/palantir/{name}",
        clone_url=f"https://github.com/palantir/{name}.git",
        language="Python",
        stars=stars,
        forks=0,
        size=1,
        topics=[],
        created_at=now,
        updated_at=now,
        archived=archived,
        private=False,
    )


def test_fast_path_organizes_by_detected_language(tmp_path):
    manager = RepositoryManager(tmp_path)
    manager.github_client = Mock(spec=GitHubClient)
    all_repos = manager.repos_dir / "all_repos"

    for index in range(200):
        repo_dir = all_repos / f"repo-{index:03d}"
        repo_dir.mkdir(parents=True)
        (repo_dir / "main.py").write_text("print('hello')\n", encoding="utf-8")

    result = asyncio.run(manager.clone_all_repositories(force_update=False))

    assert result["success"] is True
    manager.github_client.get_all_repositories.assert_not_called()
    assert (manager.repos_dir / "by_language" / "python" / "repo-000").exists()
    assert not (manager.repos_dir / "by_language" / "unknown").exists()


def test_already_downloaded_path_uses_github_metadata(tmp_path):
    manager = RepositoryManager(tmp_path)
    repo_dir = manager.repos_dir / "all_repos" / "star-repo"
    repo_dir.mkdir(parents=True)
    (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")

    manager.github_client = Mock(spec=GitHubClient)
    manager.github_client.get_all_repositories.return_value = [
        _make_repo_info("star-repo", stars=2500, archived=True)
    ]

    result = asyncio.run(manager.clone_all_repositories(force_update=False))

    assert result["success"] is True
    assert (manager.repos_dir / "popular" / "star-repo").exists()
    assert (manager.repos_dir / "archived" / "star-repo").exists()
    assert (manager.repos_dir / "by_language" / "python" / "star-repo").exists()


def test_cleanup_keep_popular_uses_metadata_index(tmp_path):
    manager = RepositoryManager(tmp_path)
    manager.setup_repository_structure()
    all_repos = manager.repos_dir / "all_repos"
    for name in ("popular-repo", "normal-repo"):
        repo_dir = all_repos / name
        repo_dir.mkdir(parents=True)
        (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")

    manager._metadata_index_path.parent.mkdir(parents=True, exist_ok=True)
    manager._metadata_index_path.write_text(
        json.dumps({
            "popular-repo": {"language": "python", "stars": 5000, "archived": False},
            "normal-repo": {"language": "python", "stars": 5, "archived": False},
        }),
        encoding="utf-8",
    )

    result = manager.cleanup_repositories(keep_popular=True)

    assert result["removed_repositories"] == 1
    assert (all_repos / "popular-repo").exists()
    assert not (all_repos / "normal-repo").exists()


def test_cleanup_keep_popular_without_popularity_metadata_preserves_repos(tmp_path):
    manager = RepositoryManager(tmp_path)
    manager.setup_repository_structure()
    repo_dir = manager.repos_dir / "all_repos" / "repo-a"
    repo_dir.mkdir(parents=True)
    (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")

    result = manager.cleanup_repositories(keep_popular=True)

    assert result["removed_repositories"] == 0
    assert repo_dir.exists()


def test_cleanup_keep_popular_preserves_repos_missing_from_partial_index(tmp_path):
    manager = RepositoryManager(tmp_path)
    manager.setup_repository_structure()
    all_repos = manager.repos_dir / "all_repos"
    for name in ("known-popular", "known-normal", "not-in-index"):
        repo_dir = all_repos / name
        repo_dir.mkdir(parents=True)
        (repo_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")

    manager._metadata_index_path.parent.mkdir(parents=True, exist_ok=True)
    manager._metadata_index_path.write_text(
        json.dumps({
            "known-popular": {"language": "python", "stars": 5000, "archived": False},
            "known-normal": {"language": "python", "stars": 5, "archived": False},
        }),
        encoding="utf-8",
    )

    result = manager.cleanup_repositories(keep_popular=True)

    assert result["removed_repositories"] == 1
    assert (all_repos / "known-popular").exists()
    assert not (all_repos / "known-normal").exists()
    assert (all_repos / "not-in-index").exists()
