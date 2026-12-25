"""Regression tests for the advanced statistical analysis example."""

import asyncio
import importlib.util
import os
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_example():
    spec = importlib.util.spec_from_file_location(
        "advanced_statistical_analysis",
        REPO_ROOT / "examples" / "advanced_statistical_analysis.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generate_comprehensive_report_writes_summary(tmp_path):
    module = _load_example()
    analyzer = module.AdvancedCodeStatistics(output_dir=tmp_path / "advanced_analysis_results")

    df = pd.DataFrame([
        {
            "repository": "demo",
            "language": "python",
            "complexity_score": 4.0,
            "avg_words_per_line": 6.0,
            "comment_ratio": 0.2,
        }
    ])
    stats_results = {
        "anova_tests": {
            "language": {"complexity_score": {"significant": True}},
        },
        "pca_analysis": {"explained_variance_ratio": [0.5, 0.25]},
        "clustering_analysis": {"optimal_clusters": 3},
    }
    viz_files = {"pca_analysis": "/tmp/pca.png", "missing": ""}

    report_path = analyzer.generate_comprehensive_report(df, stats_results, viz_files)

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "Advanced Statistical Analysis Report" in content
    assert "ANOVA tests: 1 (1 significant" in content
    assert "PCA variance explained: 50.0%" in content
    assert "Clustering: 3 clusters" in content
    assert "- pca_analysis:" in content


def test_run_advanced_analysis_writes_report(tmp_path, monkeypatch):
    module = _load_example()
    repo_dir = tmp_path / "repos" / "all_repos" / "demo"
    repo_dir.mkdir(parents=True)
    (repo_dir / "app.py").write_text(
        "def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "class Greeter:\n"
        "    def greet(self):\n"
        "        return 'hi'\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")

    asyncio.run(module.run_advanced_analysis())

    report = tmp_path / "advanced_analysis_results" / "reports" / "comprehensive_report.md"
    assert report.exists()


def test_collect_comprehensive_metrics_handles_docs_only_repos(tmp_path):
    module = _load_example()
    repo_dir = tmp_path / "repos" / "all_repos" / "docs-only"
    repo_dir.mkdir(parents=True)
    (repo_dir / "README.md").write_text("# Documentation only\n", encoding="utf-8")

    analyzer = module.AdvancedCodeStatistics(output_dir=tmp_path / "out")
    df = analyzer.collect_comprehensive_metrics(tmp_path / "repos")

    assert df.empty


def test_run_advanced_analysis_docs_only_exits_cleanly(tmp_path, monkeypatch, capsys):
    module = _load_example()
    repo_dir = tmp_path / "repos" / "all_repos" / "docs-only"
    repo_dir.mkdir(parents=True)
    (repo_dir / "README.md").write_text("# Documentation only\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")

    with pytest.raises(SystemExit):
        asyncio.run(module.run_advanced_analysis())

    assert "No data collected" in capsys.readouterr().out
