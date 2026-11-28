#!/usr/bin/env python3
"""Static parity gate for the BaseOp migration (plan §5 E1–E3).

Compares the *old* central registration tables (pinned to a baseline commit)
against the *new* per-module ``@register`` classes, without importing torch:

    E1  schema strings           — set equality
    E2  (kernel_name, object)    — set equality
    E3  OpType registration names — set equality

Usage::

    python3 tools/check_operator_parity.py [--baseline 35eb50d] [--partial]
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = "sgl_npu_mega/operators/python"
TRITON_ROOT = "sgl_npu_mega/operators/triton"


def _git_show(rev: str, path: str) -> str:
    return subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout


def _const_arg(call: ast.Call, index: int = 0) -> str | None:
    if len(call.args) <= index:
        return None
    arg = call.args[index]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return None


def _calls(tree: ast.AST, name: str) -> list[ast.Call]:
    """Calls spelled either ``name(...)`` or ``obj.name(...)``."""
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == name:
            out.append(node)
        elif isinstance(func, ast.Name) and func.id == name:
            out.append(node)
    return out


def old_schemas(baseline: str) -> set[str]:
    schemas: set[str] = set()
    for path, libs in ((f"{PY_ROOT}/__init__.py", ("ascendc_lib",)),
                       (f"{TRITON_ROOT}/__init__.py", ("triton_lib", "lib"))):
        try:
            tree = ast.parse(_git_show(baseline, path))
        except subprocess.CalledProcessError:
            continue
        for call in _calls(tree, "define"):
            value = _const_arg(call)
            if value:
                schemas.add(value)
    return schemas


def _module_files() -> list[Path]:
    files = sorted((ROOT / PY_ROOT).glob("*.py")) + sorted((ROOT / TRITON_ROOT).glob("*.py"))
    return [f for f in files if f.name != "__init__.py"]


def _register_classes(tree: ast.AST) -> list[ast.ClassDef]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(
            (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "register")
            or (isinstance(d, ast.Name) and d.id == "register")
            for d in node.decorator_list
        ):
            out.append(node)
    return out


def _class_attr(cls: ast.ClassDef, name: str) -> str | None:
    for stmt in cls.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                        return stmt.value.value
    return None


def new_schemas() -> set[str]:
    schemas: set[str] = set()
    for path in _module_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for cls in _register_classes(tree):
            schema = _class_attr(cls, "schema")
            if schema:
                schemas.add(schema)
        # Hand-written definitions (e.g. ``all_reduce_v2``: define without impl).
        for call in _calls(tree, "define"):
            value = _const_arg(call)
            if value:
                schemas.add(value)
    # Declaration-only ops may remain in the package initializer.
    for relative in (f"{PY_ROOT}/__init__.py", f"{TRITON_ROOT}/__init__.py"):
        path = ROOT / relative
        if not path.exists():
            continue
        for call in _calls(ast.parse(path.read_text(encoding="utf-8")), "define"):
            value = _const_arg(call)
            if value:
                schemas.add(value)
    return schemas


def _module_object_names(tree: ast.AST) -> dict[str, str]:
    """Module-level string aliases: ``_KERNEL_O``/``_KERNEL_NAME`` → value."""
    names: dict[str, str] = {}
    for stmt in getattr(tree, "body", []):
        if not isinstance(stmt, ast.Assign):
            continue
        value = stmt.value
        resolved = None
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            resolved = value.value
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                and value.func.id == "kernel_object_path":
            resolved = _const_arg(value)
        if resolved is None:
            continue
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                names[target.id] = resolved
    return names


def _resolve_obj(value: ast.AST, object_names: dict[str, str]) -> str:
    if isinstance(value, ast.Name):
        return object_names.get(value.id, "<unresolved>")
    if isinstance(value, ast.Call):
        return _const_arg(value) or "<dynamic>"
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value
    return "<dynamic>"


def old_kernel_pairs(baseline: str) -> set[tuple[str, str]]:
    """(kernel_name, object_name) from the old ``KernelBundle(...)`` calls."""
    pairs: set[tuple[str, str]] = set()
    for path in subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", baseline, PY_ROOT],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.split():
        if not path.endswith(".py"):
            continue
        tree = ast.parse(_git_show(baseline, path))
        object_names = _module_object_names(tree)
        for call in _calls(tree, "KernelBundle"):
            kernel_name = None
            obj = None
            for kw in call.keywords:
                if kw.arg == "kernel_name":
                    if isinstance(kw.value, ast.Constant):
                        kernel_name = kw.value.value
                    elif isinstance(kw.value, ast.Name):
                        kernel_name = object_names.get(kw.value.id, "<dynamic>")
                    else:
                        kernel_name = "<dynamic>"
                if kw.arg == "kernel_fn":
                    obj = _resolve_obj(kw.value, object_names)
            if kernel_name:
                pairs.add((kernel_name, obj or kernel_name))
        pairs = _expand_named_record_pairs(tree, pairs)
    return pairs


def _expand_named_record_pairs(tree: ast.AST, pairs: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Resolve ``_record("name", ...)`` around a name-driven KernelBundle.

    EP ops build their bundle from a runtime ``name`` argument, but every call
    site passes a literal. Expanding those call sites makes the old and new
    forms comparable without weakening the equality check for true variants.
    """
    markers = {("<dynamic>", "<dynamic>"), ("<dynamic>", "<unresolved>")}
    if not pairs.intersection(markers):
        return pairs
    expanded = set(pairs) - markers
    for call in _calls(tree, "_record"):
        name = _const_arg(call)
        if name:
            expanded.add((name, name))
    return expanded

def new_kernel_pairs() -> set[tuple[str, str]]:
    """Kernel pairs from class defaults *and* runtime variant bundles."""
    pairs: set[tuple[str, str]] = set()
    for path in _module_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for cls in _register_classes(tree):
            kernel = _class_attr(cls, "kernel")
            if kernel:
                pairs.add((kernel, _class_attr(cls, "kernel_object") or kernel))
        # Multi-variant ops keep explicit KernelBundle objects and select one in
        # CaptureResult.options, so include those as well as class attributes.
        object_names = _module_object_names(tree)
        for call in _calls(tree, "KernelBundle"):
            kernel_name = None
            obj = None
            for kw in call.keywords:
                if kw.arg == "kernel_name":
                    if isinstance(kw.value, ast.Constant):
                        kernel_name = kw.value.value
                    elif isinstance(kw.value, ast.Name):
                        kernel_name = object_names.get(kw.value.id, "<dynamic>")
                    else:
                        kernel_name = "<dynamic>"
                elif kw.arg == "kernel_fn":
                    obj = _resolve_obj(kw.value, object_names)
            if kernel_name:
                pairs.add((kernel_name, obj or kernel_name))
        pairs = _expand_named_record_pairs(tree, pairs)
    return pairs


def old_op_types(baseline: str) -> set[str]:
    names = set()
    for path in subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", baseline, PY_ROOT],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout.split():
        if not path.endswith(".py"):
            continue
        tree = ast.parse(_git_show(baseline, path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "OpType":
                    names.add(node.attr)
    return names


def new_op_types() -> set[str]:
    names = set()
    for path in _module_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "register"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "OpType"):
                value = _const_arg(node)
                if value:
                    names.add(value)
    return names


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="35eb50d")
    parser.add_argument("--partial", action="store_true",
                        help="migration in progress: report differences, do not fail")
    args = parser.parse_args()

    failures = 0

    def report(label: str, old: set, new: set) -> None:
        nonlocal failures
        missing = old - new          # still only in the old table
        extra = new - old            # registered but never existed before
        state = "OK" if not missing and not extra else ("WIP" if args.partial else "FAIL")
        print(f"{label}: old={len(old)} new={len(new)} [{state}]")
        if missing:
            print("  not migrated yet:", sorted(map(str, missing))[:8],
                  "…" if len(missing) > 8 else "")
        if extra:
            print("  NEW (not in baseline!):", sorted(map(str, extra)))
        if missing or extra:
            if not args.partial:
                failures += 1

    report("E1 schemas", old_schemas(args.baseline), new_schemas())

    old_pairs = old_kernel_pairs(args.baseline)
    new_pairs = new_kernel_pairs()
    old_dynamic = {pair for pair in old_pairs if pair[0] == "<dynamic>"}
    new_dynamic = {pair for pair in new_pairs if pair[0] == "<dynamic>"}
    if old_dynamic or new_dynamic:
        print(f"E2 dynamic kernel-name groups (runtime variants, excluded from equality): "
              f"old={len(old_dynamic)} new={len(new_dynamic)}")
    report("E2 kernel pairs (static)", old_pairs - old_dynamic, new_pairs - new_dynamic)
    report("E3 op types", old_op_types(args.baseline), new_op_types())
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
