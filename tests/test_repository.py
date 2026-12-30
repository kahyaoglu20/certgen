"""Integrity of the repository: code, experiments, artifacts, reproduction."""
import ast
import io
import json
import os
import re

import pytest

from conftest import ROOT, artifact

CODE_DIRS = ("certgen", "experiments", "tools", "tests")


def _python_files():
    for d in CODE_DIRS:
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            if f.endswith(".py"):
                yield os.path.join(d, f)


def test_no_undefined_names_or_unused_imports():
    pyflakes = pytest.importorskip("pyflakes.api")
    from pyflakes.reporter import Reporter
    problems = []
    for rel in _python_files():
        buf = io.StringIO()
        with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
            pyflakes.check(fh.read(), rel, Reporter(buf, buf))
        problems += buf.getvalue().splitlines()
    assert problems == []


def test_every_experiment_states_what_it_writes():
    for f in sorted(os.listdir(os.path.join(ROOT, "experiments"))):
        if f.endswith(".py") and not f.startswith("_"):
            with open(os.path.join(ROOT, "experiments", f), encoding="utf-8") as fh:
                doc = ast.get_docstring(ast.parse(fh.read())) or ""
            assert re.search(r"results/[a-z0-9_]+\.json", doc), f


def _generators():
    out = {}
    for d in ("experiments", "tools"):
        for f in sorted(os.listdir(os.path.join(ROOT, d))):
            if f.endswith(".py"):
                with open(os.path.join(ROOT, d, f), encoding="utf-8") as fh:
                    src = fh.read()
                for name in re.findall(r"([a-z0-9_]+\.json)", src):
                    out.setdefault(name, []).append(f"{d}/{f}")
    return out


def test_every_artifact_has_a_generator():
    gens = _generators()
    orphans = [f for f in os.listdir(os.path.join(ROOT, "results"))
               if f.endswith(".json") and f not in gens]
    assert orphans == []


def test_experiments_are_listed_in_their_readme():
    with open(os.path.join(ROOT, "experiments", "README.md"), encoding="utf-8") as fh:
        readme = fh.read()
    missing = [f for f in os.listdir(os.path.join(ROOT, "experiments"))
               if f.endswith(".py") and not f.startswith("_") and f not in readme]
    assert missing == []


def test_reproduction_log_reports_no_failure():
    log = artifact("reproduction_log.json")["summary"]
    assert not log["failed"]
    assert not log["artifacts_differing"]


def test_reproduction_log_accounts_for_every_artifact():
    """The log names the machine and says of every artifact how it compared, or
    why the run did not regenerate it."""
    log = artifact("reproduction_log.json")
    assert {"processor", "logical_processors", "memory_gb", "system", "python",
            "numpy"} <= set(log["summary"]["machine"])
    stored = {f for f in os.listdir(os.path.join(ROOT, "results"))
              if f.endswith(".json") and f != "reproduction_log.json"}
    assert {a["artifact"] for a in log["artifacts"]} == stored
    assert all(a.get("reason") for a in log["artifacts"] if a["status"] == "not-regenerated")


def test_a_partial_run_updates_a_complete_log(monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(ROOT, "tools"))
    import reproduce

    def log(scripts, artifacts):
        return {"_definition": "", "scripts": [{"script": s, "status": "ok"} for s in scripts],
                "artifacts": [{"artifact": a, "status": st} for a, st in artifacts],
                "summary": {"version": "1", "scripts": len(scripts), "wall_seconds": 5.0,
                            "mode": {}, "machine": {"python": "3"}}}
    base = log(["a.py", "b.py"], [("a.json", "identical"), ("b.json", "differs")])
    part = log(["b.py", "c.py"], [("a.json", "not-regenerated"), ("b.json", "reproduced"),
                                  ("c.json", "identical")])
    out = reproduce.merge(base, part)
    assert [r["script"] for r in out["scripts"]] == ["a.py", "b.py", "c.py"]
    assert [a["status"] for a in out["artifacts"]] == ["identical", "reproduced", "identical"]
    assert out["summary"]["artifacts_differing"] == [] and out["summary"]["wall_seconds"] == 10.0
    assert [p["scripts"] for p in out["summary"]["parts"]] == [2, ["b.py", "c.py"]]
    assert out["summary"]["version"] == reproduce.version()


def test_a_fresh_run_reuses_no_model_and_no_measurement(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(ROOT, "tools"))
    import reproduce
    results, cache = tmp_path / "results", tmp_path / "experiments" / "_cache"
    results.mkdir()
    for name in reproduce.RESUMABLE.values():
        (results / name).write_text('{"r_cells": [{"source": "large_n"}, {"source": null}],'
                                    ' "dhat_cells": []}', encoding="utf-8")
    for name in ("trained", "trained_splits"):
        (cache / name).mkdir(parents=True)
    (cache / "table.pool.npy").write_text("kept", encoding="utf-8")
    reproduce.drop_stored(str(tmp_path))
    assert os.listdir(results) == ["reference_tables.json"]
    assert (results / "reference_tables.json").read_text(encoding="utf-8").count("large_n") == 1
    assert os.listdir(cache) == ["table.pool.npy"]


def test_a_partial_fresh_run_keeps_what_the_other_scripts_stored(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(ROOT, "tools"))
    import reproduce
    (tmp_path / "results").mkdir()
    for name in reproduce.RESUMABLE.values():
        (tmp_path / "results" / name).write_text("{}", encoding="utf-8")
    for name in ("trained", "trained_splits"):
        (tmp_path / "experiments" / "_cache" / name).mkdir(parents=True)
    reproduce.drop_stored(str(tmp_path), ["trained_generators.py"])
    assert set(reproduce.RESUMABLE.values()) - set(os.listdir(tmp_path / "results")) == {
        "trained_generators_raw.json"}
    assert os.listdir(tmp_path / "experiments" / "_cache") == ["trained_splits"]


def test_a_zero_with_rounding_error_is_no_difference(monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(ROOT, "tools"))
    from reproduce import compare
    c = compare({"check": 0.0, "x": 1.0}, {"check": 4.4e-15, "x": 1.0})
    assert c["status"] == "reproduced" and c["zeros_with_rounding_error"] == ["/check"]
    assert compare({"x": 0.0}, {"x": 1e-9})["status"] == "differs"
    assert compare({"x": 0.0}, {"x": 0.0})["status"] == "identical"


def test_a_failing_script_runs_twice_and_leaves_its_output(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(os.path.join(ROOT, "tools"))
    import reproduce
    root, work, log = tmp_path / "root", tmp_path / "work", tmp_path / "log.json"
    for d in ("certgen", "experiments", "results"):
        (root / d).mkdir(parents=True)
    (root / "certgen" / "__init__.py").write_text('__version__ = "1"\n', encoding="utf-8")
    (root / "results" / "a.json").write_text("{}", encoding="utf-8")
    # one script fails at its first run only, the other always
    (root / "experiments" / "once.py").write_text(
        "import os\nif not os.path.exists('seen'):\n    open('seen', 'w').close()\n"
        "    raise SystemExit('first run')\n", encoding="utf-8")
    (root / "experiments" / "never.py").write_text(
        "raise SystemExit('no such table')\n", encoding="utf-8")
    monkeypatch.setattr(reproduce, "ROOT", str(root))
    monkeypatch.setattr(reproduce, "machine", dict)
    assert reproduce.main(["--work", str(work), "--log", str(log)]) == 1
    out = json.loads(log.read_text(encoding="utf-8"))
    assert [(r["script"], r["status"], r["attempts"]) for r in out["scripts"]] == [
        ("experiments/never.py", "failed", 2), ("experiments/once.py", "ok", 2)]
    assert "no such table" in (work / "failed" / "never.py.txt").read_text(encoding="utf-8")


def test_readme_usage_example_runs():
    """The Python example of README.md runs as written on a synthetic table."""
    import certgen as cg
    text = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    code = re.search(r"```python\n(.*?)```", text, re.S).group(1)
    ns = {"X_real": cg.data.gaussian_copula(4000, d=6, seed=1),
          "X_generated": cg.data.gaussian_copula(2000, d=6, seed=2)}
    exec(compile(code, "README.md", "exec"), ns)


def test_package_metadata_is_complete():
    tomllib = pytest.importorskip("tomllib")
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as fh:
        meta = tomllib.load(fh)["project"]
    assert meta["license"] == "MIT" and meta["authors"]
    assert os.path.exists(os.path.join(ROOT, "LICENSE"))
    assert os.path.exists(os.path.join(ROOT, "CITATION.cff"))


def test_project_is_self_contained():
    """No file refers to material outside the project or to a local machine."""
    outside = re.compile("|".join([
        r"\bHist" + r"ory/",                  # an archive beside the project
        r"\.\./\.\./",                        # paths above the project root
        r"[A-Za-z]:[\/]+Users[\/]",         # Windows home directories
        r"/home/[a-z]", r"/Users/[A-Za-z]",   # Unix home directories
    ]))
    this = os.path.abspath(__file__)
    found = []
    for dp, dn, fs in os.walk(ROOT):
        dn[:] = [d for d in dn if d not in (".git", ".lake", "__pycache__", ".venv",
                                            ".pytest_cache") and not d.endswith(".egg-info")]
        for f in fs:
            p = os.path.join(dp, f)
            if p == this or not f.endswith((".py", ".md", ".tex", ".bib", ".toml",
                                            ".cff", ".lean", ".json", ".txt")):
                continue
            with open(p, encoding="utf-8", errors="replace") as fh:
                if outside.search(fh.read()):
                    found.append(os.path.relpath(p, ROOT))
    assert found == []
