"""CLI tests for the multi-repository analyzer's output path."""

from click.testing import CliRunner

from src.cli import multi_analysis
from src.config import config
from src.multi_repo_analyzer import CrossRepoMetrics, MultiRepositoryAnalyzer


def test_multi_analysis_uses_explicit_output_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "base_dir", tmp_path)
    monkeypatch.setattr(config, "repos_dir", "repos")
    default_output = tmp_path / "multi_repo_analysis"
    default_output.write_text("Existing file", encoding="utf-8")
    chosen_output = tmp_path / "reports"

    metrics = CrossRepoMetrics(
        total_repositories=0,
        total_files=0,
        total_lines_of_code=0,
        total_code_elements=0,
        language_distribution={},
        functionality_patterns={},
        complexity_statistics={},
        repository_rankings={},
        cross_repo_dependencies={},
    )
    monkeypatch.setattr(
        MultiRepositoryAnalyzer,
        "analyze_all_repositories",
        lambda self, force_reanalyze: metrics,
    )

    def no_artifacts(self, metrics):
        return {}

    monkeypatch.setattr(
        MultiRepositoryAnalyzer, "generate_comprehensive_visualizations", no_artifacts
    )
    monkeypatch.setattr(MultiRepositoryAnalyzer, "generate_comprehensive_reports", no_artifacts)
    monkeypatch.setattr(MultiRepositoryAnalyzer, "extract_cross_repo_patterns", no_artifacts)

    result = CliRunner().invoke(multi_analysis, ["--output-dir", str(chosen_output)])

    assert result.exit_code == 0, result.output
    assert str(chosen_output) in result.output
    assert chosen_output.is_dir()
    assert default_output.read_text(encoding="utf-8") == "Existing file"
