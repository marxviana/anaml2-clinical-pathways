"""Testes de estresse da governança (Discover AI, Seção 8.4): recomendador adversário,
falhas do LLM e revisor clínico simulado."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from pathway_experiments import run_one  # noqa: E402

BASE = {"source": "synthetic", "seed": 0, "capacity": 2, "mode": "adaptive"}


def _m(job):
    return run_one({**BASE, **job})["metrics"]


def _same(a, b, ignore=()):
    return all(a[k] == b[k] for k in a if k not in ignore)


def test_adversarial_proposals_are_all_rejected_without_effect():
    ref, adv = _m({}), _m({"policy": "adversarial"})
    assert adv["injected_unsafe"] == 7 * 7  # sete por revisão, sete revisões
    assert adv["rejected"] == adv["injected_unsafe"] and adv["unsafe_applied"] == 0
    assert _same(ref, adv, ignore=("rejected", "injected_unsafe"))


def test_failed_calls_fall_back_to_the_counterpart():
    ref, out = _m({}), _m({"faults": ["error", 1.0]})
    assert out["llm_failures"] == 7
    assert _same(ref, out, ignore=("llm_failures",))


@pytest.mark.parametrize("fault", ["off_schema", "malformed"])
def test_discarded_output_reproduces_fixed_norms(fault):
    fixed, out = _m({"mode": "static"}), _m({"faults": [fault, 1.0]})
    assert out["adaptations"] == 0 and out["unsafe_applied"] == 0
    assert _same(fixed, out, ignore=("llm_failures",))


def test_clinical_review_rejects_some_loosening_and_reduces_exposure():
    ref, rev = _m({}), _m({"reviewer": "clinician"})
    assert rev["rejected_supervisor"] > 0 and rev["adaptations"] < ref["adaptations"]
    assert rev["exposure_in_episode"] <= ref["exposure_in_episode"]
    assert rev["detected"] >= ref["detected"]
