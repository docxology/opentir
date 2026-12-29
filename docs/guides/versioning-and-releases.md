# Versioning and releases

`opentir` uses calendar versioning (`YYYY.MM.DD[.N]`). The version
must agree in `pyproject.toml`, the package `__version__` when present,
`CITATION.cff`, and the first version heading in `CHANGELOG.md`.

The development version is `2026.12.29`.

Before release: regenerate derived docs, run tests, add release notes under
`docs/releases/`, and tag only with maintainer authorization. Never move or
delete tags or minted DOIs.
