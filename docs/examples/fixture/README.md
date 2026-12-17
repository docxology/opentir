# Inventory source fixture

[stock.py](stock.py) provides a function and a class with a method. Opentir
reads the module as Python source and extracts its declarations.

Complete the [locked setup](../../setup.md), then start from the repository
root. This runs analysis with a separate working directory and the default
log format.

```sh
(
  set -eu
  root="$(pwd -P)"
  work="$(mktemp -d)"
  cd "$work"
  unset GITHUB_TOKEN LOG_FORMAT
  BASE_DIR="$work" "$root/.venv/bin/opentir" analyze \
    --repo-path "$root/docs/examples/fixture" --output-dir "$work/analysis"
  printf 'Analysis output: %s\n' "$work/analysis/fixture_analysis.json"
)
```

Open the reported `fixture_analysis.json`. It reports one Python file and
three elements in `all_elements`. Expect `item_count` as a function,
`Inventory` as a class, and `is_empty` as a method. Follow the
[offline walkthrough](../../local-analysis.md) to build the site.
