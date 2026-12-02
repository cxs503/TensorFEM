"""Package-level entry for the knowledge-object (KO) ontology v1 (FEM-axis pilot).

Anchor: ``FEAT-TK-ONTOLOGY``.  The compiler implementation lives in
``tools/tk_ontology/`` (kept there so the standalone CLI
``python tools/tk_ontology/build_index.py`` keeps working unchanged); this
module is the stable *package* API through which the platform side reaches
the ontology:

* ``tensorfem`` CLI subcommand ``tk-ontology`` (see ``tensorfem.cli``),
* ``python -m tensorfem.tk_ontology [--check] [--quiet]``,
* direct imports in tests and downstream tooling.

Nothing here is a re-export shim for show: the loader below binds the real
compiler (``tools/tk_ontology/tk_ontology.py``) into ``sys.modules`` under a
package-owned name so the module is importable, inspectable and testable like
any other ``tensorfem`` module, while the tools directory stays the single
source of truth for the implementation.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

__all__ = [
    "SCHEMA_VERSION",
    "FORMS",
    "GRADES",
    "build_index",
    "validate_index",
    "metrics",
    "gap_report",
    "run_build",
    "main",
]

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools" / "tk_ontology"
_IMPL_NAME = "tensorfem._tk_ontology_impl"


def _load_impl():
    """Load tools/tk_ontology/tk_ontology.py as a package-owned module."""
    if _IMPL_NAME in sys.modules:
        return sys.modules[_IMPL_NAME]
    natural = sys.modules.get("tk_ontology")
    if natural is not None and getattr(natural, "SCHEMA_VERSION", None) is not None:
        # tools module already imported under its natural name: reuse it so
        # ``pkg.build_index is tk_ontology.build_index`` holds (one object).
        sys.modules[_IMPL_NAME] = natural
        return natural
    impl_path = _TOOLS_DIR / "tk_ontology.py"
    if not impl_path.is_file():
        raise ImportError(
            f"ontology implementation not found at {impl_path}; "
            "the tools/tk_ontology/ directory is part of the repository"
        )
    spec = importlib.util.spec_from_file_location(_IMPL_NAME, impl_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_IMPL_NAME] = module
    spec.loader.exec_module(module)
    return module


_impl = _load_impl()

SCHEMA_VERSION = _impl.SCHEMA_VERSION
FORMS = _impl.FORMS
GRADES = _impl.GRADES
build_index = _impl.build_index
validate_index = _impl.validate_index
metrics = _impl.metrics
gap_report = _impl.gap_report


def repo_root() -> Path:
    """Repository root containing this checkout (src/tensorfem/.. / ..)."""
    return Path(__file__).resolve().parents[2]


def run_build(root=None, check: bool = False, quiet: bool = False) -> dict:
    """Compile + validate the KO index; optionally write the artefacts.

    Returns a summary dict (machine-readable, no hand-copied numbers):

    * ``ok``          -- True iff validation produced zero problems
    * ``problems``    -- validator problem list (empty when ok)
    * ``metrics``     -- full metrics dict (same as fem_knowledge_metrics_v1.json)
    * ``artefacts``   -- written artefact paths (empty when ``check``)
    * ``root``        -- repository root the index was compiled from
    """
    root = Path(root) if root is not None else repo_root()
    index = build_index(root)
    problems = validate_index(index, root)
    m = metrics(index)
    summary = {
        "ok": not problems,
        "problems": problems,
        "metrics": m,
        "artefacts": [],
        "root": str(root),
    }
    if not quiet:
        print(f"KO total={m['ko_total']} forms={m['form_counts']} edges={m['edge_total']}")
        print(
            f"CASE real-evidence coverage={m['case_coverage']['rate_real_evidence']:.1%} "
            f"criterion={m['case_coverage']['rate_criterion']:.1%} "
            f"method={m['case_coverage']['rate_method']:.1%}"
        )
        print(
            f"grade agreement={m['grade_agreement']['agree']}/{m['grade_agreement']['comparable']} "
            f"({m['grade_agreement']['rate']:.1%})"
        )
    if problems:
        for p in problems:
            print(f"INVALID: {p}", file=sys.stderr)
        return summary
    if check:
        return summary
    # Write the same artefacts the standalone tool writes (single code path:
    # reuse tools/tk_ontology/build_index.py's dump/mermaid/markdown helpers).
    build_dir = _TOOLS_DIR / "build_index.py"
    spec = importlib.util.spec_from_file_location("tensorfem._tk_ontology_build", build_dir)
    builder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = builder
    spec.loader.exec_module(builder)
    out = root / "artifacts" / "ontology"
    builder.dump(out / "fem_knowledge_index_v1.json", index)
    builder.dump(out / "fem_knowledge_metrics_v1.json", m)
    builder.dump(out / "fem_knowledge_gap_report_v1.md", gap_report(index, m))
    builder.dump(out / "fem_knowledge_metrics_v1.md", builder.metrics_markdown(m))
    builder.dump(out / "fem_knowledge_graph_v1.mmd", builder.mermaid(index))
    summary["artefacts"] = [str(p) for p in sorted(out.iterdir())]
    if not quiet:
        print(f"wrote artefacts under {out.relative_to(root)}/")
    return summary


def main(argv=None) -> int:
    """``python -m tensorfem.tk_ontology`` entry point (exit 0 iff valid)."""
    import argparse

    ap = argparse.ArgumentParser(
        description="Compile and validate the TensorFEM knowledge-object index (FEAT-TK-ONTOLOGY)"
    )
    ap.add_argument("--check", action="store_true",
                    help="compile and validate without writing artefacts")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    summary = run_build(check=args.check, quiet=args.quiet)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
