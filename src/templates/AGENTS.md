# AGENTS.md — `opentir/src/templates`

> Repository-wide policy for template projects is maintained in the template repository, not restated here.

## What this is

The [documentation generator](../docs_generator.py) loads Jinja inputs from
`*.md.j2`. Keep the `.md` names at the loader boundary and in copies made
for callers. Relative links in templates resolve from the generated pages.
Run [the local walkthrough](../../docs/local-analysis.md) to verify the
resulting MkDocs site. Keep both the wheel and source distribution populated
with the same templates.
