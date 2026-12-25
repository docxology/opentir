"""Regression tests for the single-pass full-analysis chain."""

import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_comprehensive_workflow():
    spec = importlib.util.spec_from_file_location(
        "comprehensive_workflow",
        REPO_ROOT / "scripts" / "comprehensive_workflow.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_full_analysis_script_is_single_pass():
    script = (REPO_ROOT / "scripts" / "run_full_analysis.sh").read_text(
        encoding="utf-8"
    )

    assert "update_all_repos.py --force --skip-analysis" in script
    assert "comprehensive_workflow.py --local-only" in script
    assert "comprehensive_workflow.py --force" not in script


def test_comprehensive_workflow_local_only_skips_clone():
    script = _load_comprehensive_workflow()
    orchestrator = Mock()
    orchestrator.base_dir = Path("/tmp")
    orchestrator.execute_complete_workflow = AsyncMock(
        return_value={"success": False}
    )

    with patch.object(script, "OpentirOrchestrator", return_value=orchestrator):
        asyncio.run(script.run_comprehensive_analysis(local_only=True))

    orchestrator.execute_complete_workflow.assert_awaited_once()
    assert orchestrator.execute_complete_workflow.await_args.kwargs["skip_clone"] is True