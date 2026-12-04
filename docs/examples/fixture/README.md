# Inventory source fixture

[stock.py](stock.py) provides a function and a class with a method. Opentir
reads the module as Python source and extracts its declarations.

Complete the [locked setup](../../setup.md) and run the analyzer from the
repository root.

```sh
work="$(mktemp -d)"
BASE_DIR="$work" .venv/bin/opentir analyze \
  --repo-path docs/examples/fixture --output-dir "$work/analysis"
```

Open `$work/analysis/fixture_analysis.json`. It reports one Python file and
three elements in `all_elements`. Expect `item_count` as a function,
`Inventory` as a class, and `is_empty` as a method. Follow the
[offline walkthrough](../../local-analysis.md) to build the site.
