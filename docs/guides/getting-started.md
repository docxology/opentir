# Getting started

Opentir extracts source metadata from local repository checkouts and produces JSON analysis and MkDocs documentation. It uses Python's abstract syntax tree for Python source and pattern-based extraction for some other languages.

## Run the local checks

```bash
python -m pytest -q
```

Inspect [../verification.md](../verification.md) for what each check proves and
[../repository-standard.md](../repository-standard.md) for the repository
contract.
