#!/usr/bin/env python3
"""AST-driven migration of AscendC ops to the ``BaseOp``/``@register`` paradigm.

Usage::

    python3 tools/migrate_operators.py op1 op2 ...      # migrate (atomic per op)
    python3 tools/migrate_operators.py --check op1      # dry run, report only

Per op it:

1. parses ``operators/python/<op>.py`` and locates the single ``_impl_<op>`` body;
2. splits it at ``if ctx is not None:`` — prelude statements (validation etc.)
   stay in ``capture()``, the trailing ``return blockrt_ops…`` becomes ``eager()``;
3. rewrites the ``OpNode.from_capture(...)`` + ``ctx.record(...)`` tail into
   ``return CaptureResult(...)`` (``op_name``/``attrs``/``input_shape_overrides``
   go into ``options``; ``kernel_bundle=_kernel_bundle`` disappears);
4. removes the op's lines from the central ``__init__.py`` table.

Everything is validated before writing (schema must come from the *old* central
table, the new class must parse, no legacy symbols may remain), and the file is
skipped with a reason when the shape does not match.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYD = ROOT / "sgl_npu_mega/operators/python"
INIT = PYD / "__init__.py"
BASELINE = "35eb50d"


def _old_schemas() -> dict[str, str]:
    text = subprocess.run(
        ["git", "show", f"{BASELINE}:sgl_npu_mega/operators/python/__init__.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    return {m.group(1): f"{m.group(1)}({m.group(2)}) -> {m.group(3)}"
            for m in re.finditer(r'ascendc_lib\.define\("(\w+)\((.*?)\)\s*->\s*([^"]*)"\)', text, re.S)}


SCHEMAS = _old_schemas()


def class_name(op: str) -> str:
    parts = [p for p in re.split(r"[_0-9]+", op) if p]
    name = "".join(p[:1].upper() + p[1:] for p in parts) + "Op"
    return name if name[0].isalpha() else "Op" + name


def _dotted(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:                       # pragma: no cover - defensive
        return ""


def migrate(op: str, apply: bool) -> str:
    path = PYD / f"{op}.py"
    if not path.exists():
        return "no module"
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    impls = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("_impl_")]
    if len(impls) != 1:
        return f"{len(impls)} impl functions"
    fn = impls[0]

    ctx_assign = None
    guard = None
    for i, stmt in enumerate(fn.body):
        if isinstance(stmt, ast.Assign) and _dotted(stmt.targets[0]) == "ctx":
            ctx_assign = stmt
            if i + 1 < len(fn.body) and isinstance(fn.body[i + 1], ast.If):
                guard = fn.body[i + 1]
            break
    if guard is None:
        return "no `if ctx is not None:` guard"

    record_call = None
    node_call = None
    for stmt in guard.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) \
                and _dotted(stmt.value.func).endswith("OpNode.from_capture"):
            node_call = stmt.value
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call) \
                and _dotted(stmt.value.func).endswith("ctx.record"):
            record_call = stmt.value
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) \
                and _dotted(stmt.value.func).endswith("ctx.record"):
            record_call = stmt.value
    if node_call is None:
        return "no OpNode.from_capture"

    kwargs = {kw.arg: kw.value for kw in node_call.keywords if kw.arg}
    if "kernel_bundle" not in kwargs:
        return "bundle not a plain `_kernel_bundle`"
    bundle_src = _dotted(kwargs["kernel_bundle"])
    if bundle_src != "_kernel_bundle":
        # multi-bundle ops pick the bundle at runtime: keep passing it.
        bundle_override = True
    else:
        bundle_override = False

    options: list[str] = []
    op_name_src = _dotted(kwargs.get("op_name")) if "op_name" in kwargs else f'"{op}"'
    if op_name_src.strip() not in (f'"{op}"', f"'{op}'"):
        options.append(f'"op_name": {op_name_src}')
    if bundle_override:
        options.append(f'"kernel_bundle": {bundle_src}')
    if "attrs" in kwargs:
        options.append(f'"attrs": {_dotted(kwargs["attrs"])}')
    if "input_shape_overrides" in kwargs:
        options.append(f'"input_shape_overrides": {_dotted(kwargs["input_shape_overrides"])}')
    if "is_triton" in kwargs:
        options.append(f'"is_triton": {_dotted(kwargs["is_triton"])}')
    opts = f", options={{{', '.join(options)}}}" if options else ""
    record = (f"return CaptureResult(inputs={_dotted(kwargs['inputs'])}, "
              f"outputs={_dotted(kwargs['outputs'])}{opts})")

    # prelude = statements inside the guard that precede the node construction
    prelude_lines: list[str] = []
    for stmt in guard.body:
        if isinstance(stmt, ast.Assign) and stmt.value is node_call:
            break
        if isinstance(stmt, (ast.Return, ast.Expr)):
            break
        prelude_lines.extend(
            "        " + line for line in
            textwrap.dedent(
                " " * (stmt.col_offset or 0) + ast.get_source_segment(src, stmt)
            ).splitlines()
        )

    # eager = statements after the guard inside the impl
    eager_lines: list[str] = []
    after = False
    for stmt in fn.body:
        if stmt is guard:
            after = True
            continue
        if not after or stmt is ctx_assign:
            continue
        eager_lines.extend(
            "        " + line for line in
            textwrap.dedent(
                " " * (stmt.col_offset or 0) + ast.get_source_segment(src, stmt)
            ).splitlines()
        )
    if not eager_lines:
        return "no eager tail"

    kernel_m = re.search(r'^_KERNEL_NAME\s*=\s*"([^"]+)"', src, re.M)
    if kernel_m:
        kernel = kernel_m.group(1)
    else:
        kn = re.search(r'kernel_name="([^"]+)"', src)
        kernel = kn.group(1) if kn else None
    if not kernel:
        return "unknown kernel name"
    obj_m = re.search(r"kernel_object_path\(([^)]*)\)", src)
    kernel_object = obj_m.group(1).strip().strip('"') if obj_m else kernel
    op_type = re.search(r"op_type=OpType\.(\w+)", src).group(1)
    k_type = re.search(r"kernel_type=KernelType\.(\w+)", src).group(1)

    # Rebuild a signature that preserves annotations/defaults verbatim.
    sig_src = ast.get_source_segment(src, fn).split(":\n", 1)[0]
    arg_src = sig_src.split("(", 1)[1].rsplit(")", 1)[0].replace("\n", " ").strip()
    arg_src = re.sub(r"\s+", " ", arg_src)

    needs_optional = "Optional[" in arg_src
    out = [f'"""{op} — AscendC op (BaseOp + ``@register`` paradigm).', "",
           "Under capture it records an ``OpNode`` with the pre-compiled kernel; in",
           'eager mode it calls the C++ host wrapper directly via pybind11.',
           '"""', ""]
    if needs_optional:
        out.append("from typing import Optional")
        out.append("")
    out += ["import torch", "from torch import Tensor", "",
            "from blade.graph.ops import AscendCOp, CaptureResult, KernelType, OpType, register", "",
            "from sgl_npu_mega.operators.python import blockrt_ops", "",
            f'{op_type} = OpType.register("{op_type}")', "", "",
            f'@register("mk_ascendc", op_type={op_type}, kernel_type=KernelType.{k_type})',
            f"class {class_name(op)}(AscendCOp):",
            f'    schema = "{SCHEMAS[op]}"',
            f'    kernel = "{kernel}"']
    if kernel_object != kernel:
        out.append(f'    kernel_object = "{kernel_object}"')
    out += ["", f"    def capture(self, {arg_src}):"]
    out += prelude_lines + ["        " + record]
    out += ["", f"    def eager(self, {arg_src}):"]
    out += eager_lines
    new = "\n".join(out) + "\n"

    ast.parse(new)
    tail = new.split("class ", 1)[1]
    for legacy in ("_kernel_bundle", "_get_capture_context"):
        if legacy in tail:
            return f"legacy {legacy} left"
    if apply:
        path.write_text(new, encoding="utf-8")
    return "ok"


def drop_from_table(ops: list[str]) -> None:
    text = INIT.read_text(encoding="utf-8")
    for op in ops:
        for pattern in (rf'ascendc_lib\.define\("{op}\([^"]*"\)\n',
                        rf'from \.{op} import _impl_\w+[^\n]*\n',
                        rf'ascendc_lib\.impl\("{op}", _impl_\w+, "PrivateUse1"\)\n',
                        rf'\n    "{op}",'):
            text = re.sub(pattern, "", text)
    INIT.write_text(text, encoding="utf-8")


def main(argv: list[str]) -> int:
    apply = "--check" not in argv
    ops = [a for a in argv if not a.startswith("--")]
    done, skipped = [], []
    for op in ops:
        status = migrate(op, apply)
        (done if status == "ok" else skipped).append(op)
        print(f"{op:36s} {status}")
    if apply and done:
        drop_from_table(done)
    print(f"\nmigrated={len(done)} skipped={len(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
