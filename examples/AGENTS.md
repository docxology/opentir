# Maintaining Opentir example scripts

Keep [basic_usage.py](basic_usage.py) aligned with the orchestration API in
[src/main.py](../src/main.py).

For [advanced statistics](advanced_statistical_analysis.py), use a workspace
with saved multi-repository analysis and keep generated
`advanced_analysis_results/` out of commits. Check the [root launcher](../run.sh)
when changing the script's inputs or invocation.

Use the [local walkthrough](../docs/local-analysis.md) to verify the current
CLI against the checked-in fixture.
