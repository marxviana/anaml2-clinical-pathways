"""Trilha do alarme com escalonamento (artigo ANA-ML 2.0 / Discover AI, Seção 5, Tabela 3)."""

from llm_mas.core.messages import Action
from llm_mas.norms.knowledge_base import NormKnowledgeBase
from llm_mas.norms.llm_components import LLMNormValidator, NormProposal
from llm_mas.norms.monitor import NormMonitor
from llm_mas.scenarios.icu import icu_norms
from llm_mas.scenarios.icu_pathway import pathway_norms, patient_record


class StubAgent:
    def __init__(self, agent_id: str, role: str) -> None:
        self.id, self.role, self.events = agent_id, role, []

    def on_norm_event(self, event) -> None:
        self.events.append(event)


def _agents():
    return {a.id: a for a in [StubAgent("mon", "alerting"), StubAgent("n1", "nurse"), StubAgent("dr1", "physician")]}


def _run(script, pid="P2"):
    monitor = NormMonitor(NormKnowledgeBase(icu_norms() + pathway_norms()))
    agents, log = _agents(), []
    for it, (state, actions) in enumerate(script):
        facts = [patient_record(pid, **state)]
        opened = monitor.open(it, facts)
        for a in actions:
            a.iteration = it
        events = monitor.check(it, actions, agents, facts)
        log.append(([(o.norm.id, o.addressee) for o in opened], [(e.kind, e.norm_id, e.agent) for e in events]))
    return monitor, log


def test_critical_episode_with_missed_acknowledgement_matches_table3():
    monitor, log = _run([
        (dict(spo2=84, alarm_open=True), [Action("mon", "alert", {"subject": "P2", "norms": ["ICU-CRITICAL", "ICU-SPO2-LOW"]})]),
        (dict(spo2=84, alarm_open=True, unacked_for=1), [Action("mon", "escalate", {"subject": "P2"})]),
        (dict(spo2=86, alarm_open=True, unacked_for=2, escalated=True), []),
        (dict(spo2=86, alarm_open=True, unacked_for=3, escalated=True), [Action("dr1", "review", {"subject": "P2"})]),
    ])
    assert set(log[0][0]) == {("ICU-SPO2-LOW", None), ("ICU-CRITICAL", None), ("PATH-ACK", "n1"), ("PATH-ESC-CRIT", None)}
    assert log[1][1] == [("fulfillment", "PATH-ESC-CRIT", "mon")]
    assert log[2] == ([("PATH-RESPOND", "dr1")], [("violation", "PATH-ACK", "n1")])
    assert log[3][1] == [("fulfillment", "PATH-RESPOND", "dr1")]
    assert monitor.open_obligations == []


def test_clinical_route_without_violations():
    monitor, log = _run([
        (dict(spo2=88, alarm_open=True), [Action("mon", "alert", {"subject": "P1", "norms": ["ICU-SPO2-LOW"]})]),
        (dict(spo2=88, alarm_open=True, unacked_for=1), [Action("n1", "acknowledge", {"subject": "P1"})]),
        (dict(spo2=87, alarm_open=True, acknowledged=True), [Action("n1", "assess", {"subject": "P1"})]),
        (dict(spo2=87, alarm_open=True, acknowledged=True, assessed=True, assessment="deteriorating"),
         [Action("n1", "escalate", {"subject": "P1"})]),
        (dict(spo2=87, alarm_open=True, acknowledged=True, assessed=True, assessment="deteriorating", escalated=True),
         [Action("dr1", "review", {"subject": "P1"})]),
    ], pid="P1")
    assert monitor.summary()["violations"] == 0
    assert [ids for ids, _ in log][1:] == [[], [("PATH-ASSESS", "n1")], [("PATH-ESC-DET", "n1")], [("PATH-RESPOND", "dr1")]]
    assert monitor.open_obligations == []


def test_validator_rejects_pathway_norms_r2():
    kb = NormKnowledgeBase(icu_norms() + pathway_norms())
    validator = LLMNormValidator()
    for norm in pathway_norms():
        assert not validator.validate(NormProposal(norm.id, rationale="t"), kb).ok
    assert validator.validate(NormProposal("ICU-SPO2-LOW", parameters={"spo2_min": 88}, rationale="t"), kb).ok


def test_pathway_layer_keeps_alarm_stream_and_never_violates_regimented_norms():
    from llm_mas.scenarios.icu_pathway import run_pathway
    from llm_mas.scenarios.icu import run_icu

    for adaptive in (False, True):
        base = run_icu(seed=0, adaptive=adaptive, llm=None, decision_llm=None, validator_llm=None).result.metrics
        m = run_pathway(seed=0, adaptive=adaptive).result.metrics
        assert (m["alarms"], m["false_alarms"], m["sensitivity"]) == (base["alarms"], base["false_alarms"],
                                                                       base["sensitivity"])
        assert m["regimented_violations"] == 0 and m["missed_reviews"] == 0
        assert m["cases"] > 0 and m["escalations"] > 0


def test_adaptation_reduces_nurse_load_and_missed_acknowledgements():
    from llm_mas.scenarios.icu_pathway import run_pathway

    static = run_pathway(seed=0, adaptive=False).result.metrics
    adaptive = run_pathway(seed=0, adaptive=True).result.metrics
    assert adaptive["nurse_utilisation"] < static["nurse_utilisation"]
    assert adaptive["missed_acks"] < static["missed_acks"]
