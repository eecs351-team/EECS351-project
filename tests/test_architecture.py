"""CLI migration and dependency-direction checks, independent of datasets."""

import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / "tests/regression/fixtures/contracts.json").read_text(encoding="utf-8"))
MIGRATION = {
    "src.task1": "src.experiments.cifake_analysis",
    "src.rajuface": "src.experiments.rajuface_analysis",
    "src.task2": "src.experiments.feature_comparison",
    "src.task3": "src.experiments.classifier_comparison",
}


class ArchitectureTests(unittest.TestCase):
    def test_cli_flags_types_defaults_and_help_text_are_preserved(self):
        for old, new in MIGRATION.items():
            with self.subTest(module=new):
                path = ROOT / Path(*new.split(".")).with_suffix(".py")
                tree = ast.parse(path.read_text(encoding="utf-8"))
                # Python 3.13 omits empty fields by default; the fixture uses
                # the complete Python 3.12 representation of the same AST.
                dump_options = {"show_empty": True} if sys.version_info >= (3, 13) else {}
                calls = [ast.dump(node, **dump_options) for node in ast.walk(tree)
                         if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                         and node.func.attr == "add_argument"]
                self.assertEqual(calls, CONTRACT["cli_arguments"][old])
                result = subprocess.run([sys.executable, "-m", new, "--help"], cwd=ROOT,
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--output-dir", result.stdout)
                self.assertNotIn("Task 2:", result.stdout)
                self.assertNotIn("Task 3:", result.stdout)

    def test_core_layers_never_import_experiments_and_import_graph_has_no_cycles(self):
        graph = {}
        for path in (ROOT / "src").rglob("*.py"):
            module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
            if module.endswith(".__init__"):
                module = module.removesuffix(".__init__")
            package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
            dependencies = set()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    target = importlib.util.resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
                    if target and target.startswith("src."):
                        dependencies.add(target)
            graph[module] = dependencies
            if not module.startswith("src.experiments"):
                self.assertFalse(any(d.startswith("src.experiments") for d in dependencies), module)
            else:
                self.assertFalse(any(d.startswith("src.experiments.") for d in dependencies), module)
            if module.startswith("src.features"):
                self.assertTrue(all(d.startswith("src.features") for d in dependencies), module)
        def visit(module, ancestors):
            self.assertNotIn(module, ancestors, f"Import cycle: {ancestors} -> {module}")
            for dependency in graph.get(module, ()):
                visit(dependency, (*ancestors, module))
        for module in graph:
            visit(module, ())

    def test_obsolete_entry_points_are_removed(self):
        for name in ("task1", "task2", "task3", "rajuface"):
            self.assertFalse((ROOT / "src" / f"{name}.py").exists())
        self.assertIn("src.experiments.cifake_analysis", (ROOT / "demo.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
