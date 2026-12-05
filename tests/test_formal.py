"""The Lean developments: sources against the recorded builds."""
import build_lean
from conftest import artifact


def test_core_build_record_certifies_the_current_code():
    rec = artifact("lean_build.json")
    assert rec["status"] == "clean" and rec["warnings"] == 0
    assert rec["code_sha256"] == build_lean.code_sha256(False)


def test_bridge_build_record_certifies_the_current_code():
    rec = artifact("lean_bridge_build.json")
    assert rec["status"] == "clean" and rec["warnings"] == 0
    assert rec["code_sha256"] == build_lean.code_sha256(True)


def test_no_proof_is_left_open():
    assert build_lean.sorry_free()


def test_axioms_of_every_exported_result_are_pinned():
    assert build_lean.pinned_results() == artifact("lean_build.json")["pinned_results"]


STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def test_every_statement_of_the_paper_is_pinned():
    """BridgePaper.lean names the statements of the paper; each name is
    pinned, the record matches the index, and no name uses an axiom beyond
    the three standard ones of Lean."""
    ps = build_lean.paper_statements()
    assert ps == artifact("lean_bridge_build.json")["paper_statements"]
    assert ps["names"] == ps["pinned"] > 0
    for key in ps["axioms"]:
        used = set() if key == "none" else {a.strip() for a in key.split(",")}
        assert used <= STANDARD_AXIOMS, key


def test_bridge_record_lists_the_built_modules():
    assert artifact("lean_bridge_build.json")["modules"] == build_lean.bridge_modules()


def test_appendix_c_lists_every_statement_of_the_index():
    """Every name of BridgePaper.lean appears in Appendix C of the paper,
    and Appendix C names no statement that the index does not have."""
    import os
    import re
    with open(os.path.join(build_lean.ROOT, "paper", "main.tex"), encoding="utf-8") as fh:
        tex = fh.read()
    appendix = tex[tex.index(r"\label{app:formal}"):]
    flat = appendix.replace(r"\allowbreak{}", "").replace(r"\_", "_")
    with open(build_lean.PAPER_INDEX, encoding="utf-8") as fh:
        names = set(re.findall(r"^alias (\w+) :=", fh.read(), re.M))
    cited = {m for m in re.findall(r"\\texttt\{([\w.]+)\}", flat)
             if not m.startswith("Certgen") and "." not in m}
    assert cited, "no Lean name found in Appendix C"
    assert {n for n in names if n not in flat} == set()
    assert cited <= names
    # the names of the core that Appendix C cites are pinned in Boundary.lean,
    # with no axiom beyond the standard ones (the appendix says so)
    core = {m for m in re.findall(r"\\texttt\{([\w.]+)\}", flat)
            if m.startswith("Certgen.")}
    with open(os.path.join(build_lean.FORMAL, "CertgenFormal", "Boundary.lean"),
              encoding="utf-8") as fh:
        boundary = fh.read()
    assert core
    for m in core:
        assert f"#print axioms {m}\n" in boundary, m
        pin = re.search(r"info: '" + re.escape(m) + r"' (depends on axioms: \[([^\]]*)\]"
                        r"|does not depend on any axioms)", boundary)
        assert pin, m
        used = {a.strip() for a in (pin.group(2) or "").split(",") if a.strip()}
        assert used <= STANDARD_AXIOMS, m
