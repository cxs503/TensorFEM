"""m38128: patch the certificate benchmark so its four figures are written to a
gate-passing location (docs/assets/aitken-interface-certificate/) and figures.json
carries repo-relative paths.  The PR push gate (tp_pusher v6.9) only admits png/log
files under a docs/ or evidence/ path segment; the artifacts-dir location was
filtered out of PR #1080 and #1604, leaving figures.json dangling in main."""
import io

P = "benchmarks/xval_aitken_interface_certificate.py"
src = io.open(P, encoding="utf-8").read()

# 1) constants: add ROOT + FIGDIR after OUT
old = '''OUT = os.path.join(os.path.dirname(__file__),
                   "xval_aitken_interface_certificate_artifacts")
'''
new = '''OUT = os.path.join(os.path.dirname(__file__),
                   "xval_aitken_interface_certificate_artifacts")
# Figures live under docs/assets/ (gate-passing location, tp_pusher v6.9 admits
# png only under a docs/ or evidence/ path segment); figures.json carries
# repo-relative paths so the references resolve in the published tree.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "docs", "assets", "aitken-interface-certificate")
'''
assert src.count(old) == 1
src = src.replace(old, new)

# 2) _figures: create FIGDIR instead of OUT for the figure files
old = '''    os.makedirs(OUT, exist_ok=True)
    figs = []
'''
new = '''    os.makedirs(FIGDIR, exist_ok=True)
    figs = []
'''
assert src.count(old) == 1
src = src.replace(old, new)

# 3) the four figure paths
for name in ("certificate_residual_split.png", "certificate_tolerance_sweep.png",
             "aitken_unit_invariance.png", "certificate_solution_impact.png"):
    old = 'os.path.join(OUT, "%s")' % name
    new = 'os.path.join(FIGDIR, "%s")' % name
    assert src.count(old) == 1, name
    src = src.replace(old, new)

# 4) figures.json: repo-relative paths
old = '''    with open(os.path.join(OUT, "figures.json"), "w") as fh:
        json.dump([{"file": os.path.basename(p), "caption": cap} for p, cap in figs],
                  fh, indent=1)
'''
new = '''    with open(os.path.join(OUT, "figures.json"), "w") as fh:
        json.dump([{"file": os.path.relpath(p, ROOT).replace(os.sep, "/"),
                    "caption": cap} for p, cap in figs],
                  fh, indent=1)
'''
assert src.count(old) == 1
src = src.replace(old, new)

io.open(P, "w", encoding="utf-8").write(src)
print("patched OK")
