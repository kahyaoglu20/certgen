"""The command line: `evaluate` and its switch for the copying test."""
import json

import numpy as np
import pytest

from certgen import cli


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d, rng = tmp_path_factory.mktemp("csv"), np.random.default_rng(3)
    real = rng.normal(size=(800, 6))
    out = {}
    for name, X in (("real", real), ("contracted", 0.9 * rng.normal(size=(800, 6))),
                    ("copy", real)):
        out[name] = str(d / f"{name}.csv")
        np.savetxt(out[name], X, delimiter=",")
    return out


def run(capsys, *argv):
    assert cli.main(["evaluate", *argv, "--perm", "19", "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def test_rows_that_copy_nothing_are_not_called_invalid(files, capsys):
    r = run(capsys, files["real"], files["contracted"])
    assert r["leakage"]["suspected"] and r["copying"] == "undecided" and r["valid"] is None


def test_copies_are_called_invalid(files, capsys):
    r = run(capsys, files["real"], files["copy"])
    assert r["copying"] == "verbatim copies" and r["valid"] is False


def test_the_copying_test_can_be_switched_off(files, capsys):
    r = run(capsys, files["real"], files["contracted"], "--no-leakage")
    assert r["leakage"] is None and r["copying"] == "not tested" and r["valid"] is True
