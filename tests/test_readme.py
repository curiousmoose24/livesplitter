"""The README opens with compose.yml as it is: the repo's, but the build section."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_the_readme_compose_is_the_repo_compose_without_build() -> None:
    readme = (ROOT / "README.md").read_text()
    first = readme.index("```yaml\n") + len("```yaml\n")
    shown = yaml.safe_load(readme[first : readme.index("```", first)])
    compose = yaml.safe_load((ROOT / "compose.yml").read_text())
    for service in compose["services"].values():
        service.pop("build")
    assert shown == compose
    sections = [line for line in readme.splitlines() if line.startswith("## ")]
    assert sections[0] == "## compose.yml"  # the first thing in it
