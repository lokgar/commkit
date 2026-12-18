"""The layering of AGENTS.md, checked on the module-level import graph.

The graph is read from the sources (``ast``), not from ``sys.modules``:
``import commkit`` loads ``core`` and ``io`` for its top-level exports, so
what a module loads at run time says nothing about what it depends on.  An
edge is an eager import executed when the module loads; PEP 810 ``lazy``
imports, imports inside functions and under ``if TYPE_CHECKING:`` are
excluded from ``imports()`` (``all_imports()`` includes ``lazy`` imports),
and a parent package is not implied by importing its submodule.
"""

import ast
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "commkit"


def _module_name(path: Path) -> str:
    parts = path.relative_to(ROOT.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


MODULES = {_module_name(p): p for p in ROOT.rglob("*.py")}


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _top_level(body: list[ast.stmt]) -> list[ast.stmt]:
    """The statements run on import: into top-level ``if``/``try`` blocks,
    not into functions, classes or ``if TYPE_CHECKING:``."""
    out: list[ast.stmt] = []
    for node in body:
        if isinstance(node, ast.If):
            if not _is_type_checking(node.test):
                out += _top_level(node.body)
            out += _top_level(node.orelse)
        elif isinstance(node, ast.Try):
            for block in (node.body, node.orelse, node.finalbody):
                out += _top_level(block)
            for handler in node.handlers:
                out += _top_level(handler.body)
        else:
            out.append(node)
    return out


@cache
def _imports(module: str, *, include_lazy: bool) -> frozenset[str]:
    """The ``commkit`` modules ``module`` imports, optionally including ``lazy``."""
    path = MODULES[module]
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    found: set[str] = set()
    for node in _top_level(ast.parse(path.read_text()).body):
        if isinstance(node, ast.Import | ast.ImportFrom):
            if not include_lazy and getattr(node, "is_lazy", 0):
                continue
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.rsplit(".", node.level - 1)[0]
                target = f"{base}.{node.module}" if node.module else base
            else:
                target = node.module or ""
            # An ancestor package is loaded before any of its modules, so
            # ``from .. import _random`` depends on ``_random`` alone.
            if not module.startswith(target + "."):
                found.add(target)
            # ``from pkg import sub`` imports the submodule ``pkg.sub``.
            found.update(f"{target}.{a.name}" for a in node.names)
    return frozenset(m for m in found if m in MODULES and m != module)


def imports(module: str) -> frozenset[str]:
    """The ``commkit`` modules ``module`` eagerly imports when it loads."""
    return _imports(module, include_lazy=False)


def all_imports(module: str) -> frozenset[str]:
    """All ``commkit`` top-level imports of ``module``, eager and lazy."""
    return _imports(module, include_lazy=True)


def closure(start: set[str]) -> set[str]:
    """Every module loaded, through module-level imports, by ``start``."""
    seen: set[str] = set()
    stack = list(start)
    while stack:
        module = stack.pop()
        if module not in seen:
            seen.add(module)
            stack.extend(imports(module))
    return seen


def _package(prefix: str) -> set[str]:
    return {m for m in MODULES if m == prefix or m.startswith(prefix + ".")}


def test_graph_sees_known_edges() -> None:
    """The parser resolves relative, package and submodule imports."""
    assert "commkit.backend" in imports("commkit._array")
    assert "commkit.mapping.constellation" not in imports("commkit.mapping")
    assert "commkit.mapping.constellation" in all_imports("commkit.mapping")
    assert "commkit.core._signal_input" in imports("commkit.core.frame")
    assert "commkit._random" in imports("commkit.coding.exit")
    assert "commkit" not in imports("commkit.coding.exit")


@pytest.mark.parametrize(
    ("package", "forbidden"),
    [
        # Coding works on arrays; it may use Constellation, never core.
        ("commkit.coding", ("commkit.core", "commkit.io")),
        # Value objects and private math sit below core and the DSP layer.
        ("commkit.mapping.constellation", ("commkit.core", "commkit.io")),
        ("commkit.filtering.pulses", ("commkit.core", "commkit.io")),
        ("commkit._array", ("commkit.core", "commkit.mapping", "commkit.coding")),
        ("commkit._interpolation", ("commkit.core",)),
        ("commkit._cuda", ("commkit.core", "commkit.mapping", "commkit.coding")),
    ],
)
def test_lower_layers_do_not_load_upper_ones(
    package: str, forbidden: tuple[str, ...]
) -> None:
    loaded = closure(_package(package))
    bad = sorted(m for m in loaded for f in forbidden if m in _package(f))
    assert not bad, f"{package} loads {bad}"


def test_nothing_imports_plotting() -> None:
    outside = set(MODULES) - _package("commkit.plotting") - {"commkit"}
    bad = sorted(m for m in outside if all_imports(m) & _package("commkit.plotting"))
    assert not bad, f"{bad} import commkit.plotting"


def test_no_import_cycles_between_modules() -> None:
    """No module reaches itself through module-level imports (a package
    importing its own submodules is the one allowed loop)."""
    cycles = []
    for module in MODULES:
        reached = closure(set(imports(module)))
        if module in reached:
            cycles.append(module)
    allowed = {m for m in cycles if MODULES[m].name == "__init__.py"}
    # A submodule that imports its own package's __init__ closes such a loop.
    own_package = {
        m for m in cycles if any(p in closure(set(imports(m))) for p in allowed)
    }
    assert sorted(set(cycles) - allowed - own_package) == []
