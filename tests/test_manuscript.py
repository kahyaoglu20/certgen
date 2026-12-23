"""The manuscript against the artifacts: numbers, citations, figures, PDF."""
import hashlib
import os
import re
import shutil
import subprocess

import pytest

import manuscript_numbers as mn
import paper_numbers
from conftest import ROOT, artifact

PAPER = os.path.join(ROOT, "paper")


@pytest.fixture(scope="module")
def tex():
    with open(os.path.join(PAPER, "main.tex"), encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture(scope="module")
def numbers():
    return paper_numbers.all_numbers()


def test_every_computed_number_appears_in_the_manuscript(tex, numbers):
    assert mn.missing_values(tex, numbers) == []


def test_every_number_in_the_manuscript_has_a_source(tex, numbers):
    assert mn.unaccounted_literals(tex, numbers) == []


def test_source_is_ascii(tex):
    assert all(ord(c) < 128 for c in tex)


def test_versions_are_stated_consistently(tex):
    # the manuscript in paper/ is the published preprint, which can be older
    # than the software; CITATION.cff names the version of each
    import certgen
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as fh:
        pyproject = re.search(r'^version = "([^"]+)"', fh.read(), re.M).group(1)
    with open(os.path.join(ROOT, "CITATION.cff"), encoding="utf-8") as fh:
        cff = fh.read()
    software = re.search(r"^version: (\S+)", cff, re.M).group(1)
    preprint = re.search(r"^  version: (\S+)", cff, re.M).group(1)
    assert software == pyproject == certgen.__version__
    assert re.search(r"\(version (\d+\.\d+\.\d+)\)", tex).group(1) == preprint


def _cited_keys(tex):
    keys = set()
    for m in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])?\{([^}]+)\}", tex):
        keys.update(k.strip() for k in m.split(","))
    return keys


def test_citations_and_bibliography_agree(tex):
    import verify_bibliography
    with open(os.path.join(PAPER, "references.bib"), encoding="utf-8") as fh:
        entries = {e["key"] for e in verify_bibliography.parse_bib(fh.read())}
    cited = _cited_keys(mn.strip_comments(tex))
    assert cited - entries == set(), "cited but not in references.bib"
    assert entries - cited == set(), "in references.bib but never cited"


def test_every_reference_is_verified():
    import verify_bibliography
    reg = artifact("bibliography_registry.json")["summary"]
    assert not reg["mismatch"] and not reg["unresolved"]
    assert reg["verified"] + reg["manual"] == reg["entries"]
    assert not reg["consensus_disagree"]
    with open(verify_bibliography.BIB, encoding="utf-8") as fh:
        assert verify_bibliography.offline(verify_bibliography.parse_bib(fh.read())) == []


def test_figures_are_drawn_from_the_current_artifacts(tex):
    manifest = artifact("figures_manifest.json")["figures"]
    included = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}", tex))
    assert set(manifest) == included
    for fig, meta in manifest.items():
        assert os.path.exists(os.path.join(PAPER, "figures", fig))
        for name, digest in meta["inputs"].items():
            with open(os.path.join(ROOT, "results", name), "rb") as fh:
                assert hashlib.sha256(fh.read()).hexdigest() == digest, (fig, name)


def test_figures_are_set_at_the_text_width(tex):
    # drawn 6.0 in wide, the \textwidth of jmlr2e.sty, and included at that
    # width: the type keeps the sizes tools/make_figures.py sets
    included = re.findall(r"\\includegraphics\[([^\]]*)\]\{figures/([^}]+)\}", tex)
    assert included
    for options, fig in included:
        assert options == r"width=\textwidth", fig
        with open(os.path.join(PAPER, "figures", fig), "rb") as fh:
            box = re.search(rb"/MediaBox \[ *0 +0 +([\d.]+) +([\d.]+) *\]", fh.read())
        assert box is not None and abs(float(box.group(1)) - 432.0) < 0.01, fig


def test_section_structure(tex):
    sections = re.findall(r"\\section\{([^}]*)\}", mn.body(tex))
    assert sections == ["Introduction", "Related Work",
                        "The Plug-in Distance and Its Floor", "Tests",
                        "Comparing Generators and Planning Sample Size",
                        "Reporting an Evaluation", "The Benchmark Study",
                        "Validation on Trained Generators",
                        "What Finite Samples Allow One to Certify",
                        "Implementation and Formal Verification", "Discussion",
                        "Proofs", "Experimental Details",
                        "Formal Statements and Their Lean Theorems"]


def test_abstract_length(tex):
    abstract = tex[tex.index(r"\begin{abstract}"):tex.index(r"\end{abstract}")]
    words = re.sub(r"\\[a-zA-Z]+|[{}$%\\]", " ", abstract).split()
    assert len(words) <= 250


def test_no_project_internal_vocabulary(tex):
    """The manuscript describes results, not the history of the project."""
    body = mn.body(tex)
    for pattern in (r"earlier version", r"previous(?:ly)? (?:version|release)",
                    r"retract", r"\bPhase[- ]\d", r"\bR\d{1,2}\b", r"\bB-\d{2}\b",
                    r"\bsweep\b", r"test suite", r"this project"):
        assert not re.search(pattern, body, re.I), pattern


def _tool(name):
    return shutil.which(name)


@pytest.mark.skipif(not _tool("pdffonts"), reason="pdffonts not installed")
def test_pdf_embeds_every_font_and_has_no_type3():
    out = subprocess.run(["pdffonts", os.path.join(PAPER, "main.pdf")],
                         capture_output=True, encoding="utf-8", errors="replace").stdout
    rows = [r.split() for r in out.strip().splitlines()[2:] if r.strip()]
    assert rows
    assert not [r[0] for r in rows if "Type 3" in " ".join(r)]
    assert not [r[0] for r in rows if len(r) >= 7 and r[-4] == "no"]


@pytest.mark.skipif(not _tool("pdftotext"), reason="pdftotext not installed")
def test_pdf_numbering_of_formal_statements():
    text = subprocess.run(["pdftotext", "-enc", "UTF-8", os.path.join(PAPER, "main.pdf"), "-"],
                          capture_output=True, encoding="utf-8", errors="replace").stdout
    text = re.sub(r"\s+", " ", text)   # pdftotext may put each word on a line

    def stated(kind, k):
        return re.search(rf"{kind} {k} \(", text) is not None
    assert all(stated("Proposition", k) for k in range(1, 14))
    assert all(stated("Corollary", k) for k in (1, 2))
    assert all(stated("Lemma", k) for k in (1, 2))
    assert not (stated("Proposition", 14) or stated("Corollary", 3) or stated("Lemma", 3))


def test_pdf_is_newer_than_its_sources():
    pdf = os.path.getmtime(os.path.join(PAPER, "main.pdf"))
    figures = sorted(os.listdir(os.path.join(PAPER, "figures")))
    for f in ["main.tex", "references.bib"] + [os.path.join("figures", g) for g in figures]:
        assert os.path.getmtime(os.path.join(PAPER, f)) <= pdf + 1, f
