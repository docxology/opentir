"""Regression tests for the rate-limit fallback workflow script."""

import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "run_with_rate_limit_handling",
        REPO_ROOT / "scripts" / "run_with_rate_limit_handling.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_existing_repo_failure_is_returned_without_retrying():
    script = _load_script()
    orchestrator = Mock()
    orchestrator.get_workspace_status.return_value = {"repositories": {"count": 1}}
    orchestrator.execute_complete_workflow = AsyncMock(
        return_value={"success": False, "error": "injected analysis failure"}
    )

    with patch.object(
        script, "check_rate_limit_and_proceed", AsyncMock(return_value=True)
    ), patch.object(
        script, "OpentirOrchestrator", return_value=orchestrator
    ), patch.object(
        script, "MultiRepositoryAnalyzer"
    ) as multi_analyzer_class:
        result = asyncio.run(
            script.run_comprehensive_workflow_with_fallback(github_token="token")
        )

    assert result["success"] is False
    assert result["error"] == "injected analysis failure"
    assert orchestrator.execute_complete_workflow.await_count == 1
    multi_analyzer_class.assert_not_called()


def test_existing_repo_success_runs_analysis_once():
    script = _load_script()
    orchestrator = Mock()
    orchestrator.get_workspace_status.return_value = {"repositories": {"count": 1}}
    orchestrator.execute_complete_workflow = AsyncMock(return_value={"success": True})

    metrics = Mock(
        total_repositories=1,
        total_files=3,
        total_lines_of_code=30,
        total_code_elements=5,
    )
    multi_analyzer = Mock()
    multi_analyzer.analyze_all_repositories.return_value = metrics
    multi_analyzer.generate_comprehensive_visualizations.return_value = []
    multi_analyzer.generate_comprehensive_reports.return_value = []
    multi_analyzer.extract_cross_repo_patterns.return_value = {}

    with patch.object(
        script, "check_rate_limit_and_proceed", AsyncMock(return_value=True)
    ), patch.object(
        script, "OpentirOrchestrator", return_value=orchestrator
    ), patch.object(
        script, "MultiRepositoryAnalyzer", return_value=multi_analyzer
    ):
        result = asyncio.run(
            script.run_comprehensive_workflow_with_fallback(github_token="token")
        )

    assert result["success"] is True
    assert result["analysis"]["repositories"] == 1
    assert orchestrator.execute_complete_workflow.await_count == 1


def test_exhausted_rate_limit_analyzes_small_local_collection_without_github(tmp_path):
    script = _load_script()
    from src.main import OpentirOrchestrator

    repo_dir = tmp_path / "repos" / "all_repos" / "demo"
    repo_dir.mkdir(parents=True)
    (repo_dir / "app.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8"
    )

    orchestrator = OpentirOrchestrator(base_dir=tmp_path, github_token="token")
    orchestrator.github_client = Mock()
    orchestrator.github_client.get_organization_info.side_effect = AssertionError(
        "GitHub API must not be called in local-only mode"
    )
    orchestrator.github_client.get_all_repositories.side_effect = AssertionError(
        "GitHub API must not be called in local-only mode"
    )
    orchestrator.repo_manager.clone_all_repositories = AsyncMock(
        side_effect=AssertionError("clone must not be called in local-only mode")
    )

    metrics = Mock(
        total_repositories=1,
        total_files=1,
        total_lines_of_code=2,
        total_code_elements=1,
    )
    multi_analyzer = Mock()
    multi_analyzer.analyze_all_repositories.return_value = metrics
    multi_analyzer.generate_comprehensive_visualizations.return_value = []
    multi_analyzer.generate_comprehensive_reports.return_value = []
    multi_analyzer.extract_cross_repo_patterns.return_value = {}

    with patch.object(
        script, "check_rate_limit_and_proceed", AsyncMock(return_value=False)
    ), patch.object(
        script, "OpentirOrchestrator", return_value=orchestrator
    ), patch.object(
        script, "MultiRepositoryAnalyzer", return_value=multi_analyzer
    ):
        result = asyncio.run(
            script.run_comprehensive_workflow_with_fallback(github_token="token")
        )

    assert result["success"] is True
    assert result["analysis"]["repositories"] == 1
    orchestrator.github_client.get_organization_info.assert_not_called()
    orchestrator.github_client.get_all_repositories.assert_not_called()
