"""Guard maintained executable inputs against removed framework dependencies."""

import ast
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOVED = {
    "tor" + "ch",
    "torch" + "vision",
    "light" + "ning",
    "pytorch" + "_lightning",
    "torch" + "metrics",
}
DECLARED = REMOVED | {"pytorch" + "-lightning"}


def test_no_removed_imports_in_active_source() -> None:
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imports = [node.module or ""]
            else:
                continue
            assert not any(name.split(".")[0] in REMOVED for name in imports), path


def test_no_removed_hydra_targets() -> None:
    for path in (ROOT / "configs").rglob("*.yaml"):
        targets = re.findall(r"^\s*_target_:\s*([^\s#]+)", path.read_text(), flags=re.MULTILINE)
        assert not any(target.split(".")[0] in REMOVED for target in targets), path


def test_project_manifest_declares_no_removed_packages() -> None:
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dependency_lists = [manifest.get("project", {}).get("dependencies", [])]
    dependency_lists.extend(manifest.get("project", {}).get("optional-dependencies", {}).values())
    dependency_lists.extend(manifest.get("dependency-groups", {}).values())
    for dependency in (item for group in dependency_lists for item in group):
        name = re.split(r"[<>=!~;\[]", dependency, maxsplit=1)[0].strip().lower().replace("_", "-")
        assert name not in {value.replace("_", "-") for value in DECLARED}
