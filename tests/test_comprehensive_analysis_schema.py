"""Regression tests for the complexity_score analysis schema."""

import importlib.util
import json
from pathlib import Path

import pandas as pd

from src.code_analyzer import RepositoryAnalysis
from src.multi_repo_analyzer import MultiRepositoryAnalyzer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_comprehensive_analysis():
    spec = importlib.util.spec_from_file_location(
        "comprehensive_analysis",
        REPO_ROOT / "comprehensive_analysis.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reader_falls_back_to_metrics_total_complexity(tmp_path, monkeypatch):
    module = _load_comprehensive_analysis()
    monkeypatch.chdir(tmp_path)

    analysis_dir = tmp_path / "multi_repo_analysis"
    individual_dir = analysis_dir / "individual_analyses"
    individual_dir.mkdir(parents=True)
    (individual_dir / "demo_analysis.json").write_text(
        json.dumps({
            "repo_name": "demo",
            "total_files": 2,
            "total_lines": 20,
            "element_count": 3,
            "languages": {"python": 2},
            "metrics": {
                "total_complexity": 42,
                "average_file_complexity": 21,
            },
        }),
        encoding="utf-8",
    )

    analyzer = module.ComprehensiveAnalyzer()
    analyzer.analysis_dir = analysis_dir
    df = analyzer.load_analysis_data()

    assert df.loc[0, "complexity_score"] == 42


def test_writer_emits_complexity_score(tmp_path):
    analyzer = MultiRepositoryAnalyzer(
        repos_base_path=tmp_path / "repos",
        output_dir=tmp_path / "output",
    )
    analysis = RepositoryAnalysis(
        repo_name="repo",
        total_files=1,
        total_lines=5,
        languages={"python": 1},
        file_analyses=[],
        all_elements=[],
        functionality_summary={},
        metrics={"total_complexity": 37},
    )

    analyzer._save_individual_analyses([analysis])

    payload = json.loads(
        (
            tmp_path / "output" / "individual_analyses" / "repo_analysis.json"
        ).read_text(encoding="utf-8")
    )
    assert payload["complexity_score"] == 37


def test_clustering_small_dataset_returns_error():
    module = _load_comprehensive_analysis()
    analyzer = module.ComprehensiveAnalyzer()
    df = pd.DataFrame({
        "lines": [10.0, 20.0, 30.0],
        "complexity": [2.0, 4.0, 8.0],
    })

    result = analyzer.perform_clustering_analysis(df)

    assert result == {"error": "Insufficient data for clustering"}
