# Opentir interfaces

Use the [local walkthrough](../local-analysis.md) to verify code extraction
and documentation generation entirely from a known checkout. Opentir analyzes
the checkout as source text. Its generated site describes extracted structures
and heuristic summaries. See the [method limits](../method.md) before drawing
conclusions from the resulting inventory.

## Command line

The [package entry point](../../setup.py) calls the [Click group](../../src/cli.py).
The group accepts `--config-file` and `--verbose` before the subcommand.
See the [setup guide](../setup.md) for where the selected configuration reads
checkouts and writes outputs.

| Command | Reads and effects |
| --- | --- |
| `analyze --repo-path PATH --output-dir PATH` | Reads a local checkout and writes JSON analysis and a functionality matrix. |
| `generate-docs --offline --analysis-dir PATH --output-dir PATH` | Reads saved analysis and writes a Markdown site and MkDocs configuration. `--offline` skips GitHub organization lookup. |
| `multi-analysis`, `status` | The former analyzes repositories from the configured local inventory and writes aggregate analysis. The latter reports the state of the local workspace. |
| `fetch-repos`, `clone-all`, `build-complete` | These use GitHub metadata or repository transport to assemble inputs. Cloning and the complete workflow can write local checkouts. Use the configured destinations and account for provider rate limits. |
| `cleanup` | Requests confirmation before deleting selected local checkouts. `--keep-popular` affects the keep selection. Check the configured repository location before running it. |

## Checkout wrappers

[`./run.sh`](../../run.sh) runs `multi-analysis` with the checkout’s frozen
environment. `--skip-deps` skips the dependency sync, `--force-reanalysis`
forwards the force flag, and `--advanced-stats` also runs the statistical
analysis example. The wrapper creates cache directories and writes analysis
reports through the underlying commands.

[`python main.py`](../../main.py) expects existing checkouts under `repos/`.
It reads the workspace status with
[`OpentirOrchestrator`](../../src/main.py) and calls
[`MultiRepositoryAnalyzer`](../../src/multi_repo_analyzer.py) to reuse or
generate analysis, visualizations, reports and cross-repository summaries.
The complete GitHub-backed workflow is a separate CLI operation.

## Python integration

The [package initializer](../../src/__init__.py) exposes these classes.

| Interface | Responsibility |
| --- | --- |
| [`CodeAnalyzer`](../../src/code_analyzer.py) | `analyze_repository(Path(...))` returns a `RepositoryAnalysis` containing structural findings and metrics. `generate_functionality_matrix` combines existing analyses. |
| [`DocumentationGenerator`](../../src/docs_generator.py) | Owns generated Markdown, templates, and MkDocs output configuration. |
| [`GitHubClient`](../../src/github_client.py) | Reads GitHub repository metadata. Keep access tokens in the environment or supported configuration flow and out of reports. |
| [`RepositoryManager`](../../src/repo_manager.py) | Manages checkout organization, cloning and update operations. |
| [`Logger` and `ConfigManager`](../../src/utils.py) | Support diagnostic logging and configuration for the local workflow. |

The [architecture guide](../architecture.md) maps the internal analyzer,
template and orchestration modules. External dependencies for this workflow
are GitHub, Git transport and MkDocs. GitHub credentials are unnecessary for
the documented offline fixture run.
