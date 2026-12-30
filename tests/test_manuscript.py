"""Keep the technical note's numbered sources and reading guide in sync."""

import re
from pathlib import Path

import yaml


def test_numbered_sections_match_config_and_reading_guide():
    manuscript = Path(__file__).resolve().parents[1] / "docs" / "manuscript"
    config = yaml.safe_load((manuscript / "config.yaml").read_text(encoding="utf-8"))
    guide = (manuscript / "README.md").read_text(encoding="utf-8")
    linked = re.findall(r"\]\((\d+_[^()]+\.md)\)", guide)
    numbered = sorted(
        path.name for path in manuscript.glob("*.md") if re.match(r"\d+_", path.name)
    )

    assert numbered
    assert numbered == config["files"] == linked
