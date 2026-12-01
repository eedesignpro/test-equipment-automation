"""Every installed dependency has a reviewed license that allows any use.

`licenses/dependencies.toml` lists each distribution this package installs, with the license
read from its upstream project. The test walks the installed requirement tree of the package
and fails on:

- a distribution that is not in the list, such as a new dependency;
- a distribution whose declared license is not the one reviewed;
- a distribution listed under ``[restricted]``, whose license limits use.

A failure message gives the entry to add after a review of the upstream license.
"""

from __future__ import annotations

import re
import tomllib
import unittest
from importlib import metadata
from pathlib import Path

try:
    from packaging.requirements import Requirement
except ImportError as error:  # pragma: no cover
    raise ImportError(
        "The dependency license test needs `packaging` to read requirement markers. "
        "Install it in the test environment."
    ) from error

REVIEWED = Path(__file__).resolve().parents[1] / "licenses" / "dependencies.toml"


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared(dist: metadata.Distribution) -> str:
    """The license the distribution states in its metadata, in one stable string."""
    meta = dist.metadata
    expression = meta.get("License-Expression")
    if expression:
        return expression.strip()
    classifiers = sorted(
        c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")
    )
    if classifiers:
        return "; ".join(classifiers)
    text = (meta.get("License") or "").strip().splitlines()
    return text[0].strip() if text else ""


def _installed_tree(root: str, extras: list[str]) -> dict[str, metadata.Distribution]:
    """The installed distributions that `root`, with `extras`, requires, without `root`."""
    found: dict[str, metadata.Distribution] = {}
    todo: list[tuple[str, tuple[str, ...]]] = [(root, tuple(extras))]
    expanded: set[tuple[str, tuple[str, ...]]] = set()
    while todo:
        name, wanted = todo.pop()
        if (_norm(name), wanted) in expanded:
            continue
        expanded.add((_norm(name), wanted))
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        found[_norm(dist.metadata["Name"])] = dist
        environments = [{"extra": e} for e in wanted] or [{"extra": ""}]
        for line in dist.requires or []:
            requirement = Requirement(line)
            marker = requirement.marker
            if marker is None or any(marker.evaluate(env) for env in environments):
                todo.append((requirement.name, tuple(sorted(requirement.extras))))
    found.pop(_norm(root), None)
    return found


class DependencyLicenses(unittest.TestCase):
    """Runs under pytest and under unittest."""

    def setUp(self) -> None:
        self.reviewed = tomllib.loads(REVIEWED.read_text(encoding="utf-8"))
        self.tree = _installed_tree(
            self.reviewed["package"], self.reviewed.get("checked_extras", [])
        )

    def test_every_installed_dependency_has_a_reviewed_license_that_allows_any_use(
        self,
    ) -> None:
        known = {_norm(k): v for k, v in self.reviewed["reviewed"].items()}
        restricted = {
            _norm(k): v for k, v in self.reviewed.get("restricted", {}).items()
        }
        problems = []
        for name, dist in sorted(self.tree.items()):
            declared = _declared(dist)
            if name in restricted:
                problems.append(
                    f"{name} {dist.version} limits use: {restricted[name]['reason']}"
                )
            elif name not in known:
                problems.append(
                    f"{name} {dist.version} is not reviewed. Read its upstream license at this "
                    f"version, then add:\n[reviewed.{name}]\ndeclared = {declared!r}"
                )
            elif known[name]["declared"] != declared:
                problems.append(
                    f"{name} {dist.version} now declares {declared!r}; the review covered "
                    f"{known[name]['declared']!r}. Read its upstream license again."
                )
        if problems:
            self.fail("\n\n".join(problems))

    def test_the_check_finds_the_dependencies(self) -> None:
        """An empty walk would pass the license test without checking anything."""
        self.assertTrue(self.tree, f"{self.reviewed['package']} is not installed")
