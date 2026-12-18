"""Trilha do alarme com escalonamento (ANA-ML 2.0, versão Discover AI, Seção 5).

Depois do alarme, cada passo da trilha é uma obrigação:

* ``PATH-ACK``       — a enfermeira designada (``@nurse``) reconhece o alarme;
* ``PATH-ASSESS``    — a enfermeira designada avalia o paciente;
* ``PATH-ESC-DET``   — a enfermeira escalona um paciente em deterioração;
* ``PATH-ESC-UNACK`` — o sistema escalona um alarme não reconhecido (regimentada);
* ``PATH-ESC-CRIT``  — o sistema escalona valores críticos (regimentada);
* ``PATH-RESPOND``   — o médico designado (``@physician``) revisa o paciente.

Só as normas de alarme (``icu_norms``) são adaptáveis; nenhuma norma da trilha é,
de modo que o validador as rejeita antes de qualquer revisão por LLM (R2).
Prazos em iterações de monitoramento.
"""

from __future__ import annotations

import statistics
from typing import Any

from llm_mas.core.agent import Agent, Perception
from llm_mas.core.environment import Environment
from llm_mas.core.messages import Action
from llm_mas.norms.condition import Condition
from llm_mas.norms.knowledge_base import NormKnowledgeBase
from llm_mas.norms.monitor import NormMonitor
from llm_mas.norms.norm import Deontic, Norm
from llm_mas.scenarios.icu import ICUEnv, ICURun, make_patients, run_icu
from llm_mas.scenarios.icu_evidence import NEWS_THRESHOLD, news_score

UNACK_ESCALATION = 2  # iterações sem reconhecimento até o escalonamento automático


def _does(action: str) -> Condition:
    return Condition.all(("type", "==", action))


def pathway_norms() -> list[Norm]:
    o = Deontic.OBLIGATION
    critical = Condition.any(("spo2", "<", 85), ("hr", ">", 150), ("sbp", "<", 80), ("rr", ">", 35))
    return [
        Norm("PATH-ACK", "A enfermeira designada reconhece o alarme aberto.", o, "@nurse", _does("acknowledge"),
             activation=Condition.all(("alarm_open", "==", True), ("acknowledged", "==", False)),
             deadline=2, adaptable=False, lapses=True),
        Norm("PATH-ASSESS", "A enfermeira designada avalia o paciente após reconhecer o alarme.", o, "@nurse",
             _does("assess"), activation=Condition.all(("acknowledged", "==", True), ("assessed", "==", False)),
             deadline=3, adaptable=False, lapses=True),
        Norm("PATH-ESC-DET", "A enfermeira designada escalona um paciente em deterioração.", o, "@nurse",
             _does("escalate"),
             activation=Condition.all(("assessment", "==", "deteriorating"), ("escalated", "==", False)),
             deadline=1, adaptable=False),
        Norm("PATH-ESC-UNACK", "O sistema escalona um alarme não reconhecido.", o, "alerting", _does("escalate"),
             activation=Condition.all(("unacked_for", ">=", UNACK_ESCALATION), ("escalated", "==", False)),
             deadline=1, adaptable=False, regimented=True),
        Norm("PATH-ESC-CRIT", "O sistema escalona valores críticos imediatamente.", o, "alerting", _does("escalate"),
             activation=Condition(all_of=Condition.all(("escalated", "==", False)).all_of, any_of=critical.any_of),
             deadline=1, adaptable=False, regimented=True),
        Norm("PATH-RESPOND", "O médico designado revisa o paciente escalonado.", o, "@physician", _does("review"),
             activation=Condition.all(("escalated", "==", True), ("reviewed", "==", False)),
             deadline=3, adaptable=False, lapses=True),
    ]


def patient_record(pid: str, **state: object) -> dict[str, object]:
    """Fato de um paciente com o estado da trilha (valores padrão: sem alarme)."""
    base: dict[str, object] = dict(
        id=pid, nurse="n1", physician="dr1", spo2=96, hr=80, sbp=120, rr=16,
        alarm_open=False, acknowledged=False, assessed=False, assessment=None,
        escalated=False, reviewed=False, unacked_for=0)
    return {**base, **state}


# --------------------------------------------------------------------------
# Trilha integrada à simulação: ambiente, agentes e métricas
# --------------------------------------------------------------------------
REVIEW_COOLDOWN = 10  # iterações em que um paciente revisado não é reescalonado por valores críticos
PATHWAY_ACTIONS = ("acknowledge", "assess", "escalate", "review")


class PathwayMixin:
    """Acrescenta a trilha do alarme a um ``ICUEnv`` (sintético ou Pulse).

    A trilha é uma camada sobre o cenário original: alarmes, vereditos do agente
    de decisão e evidências da adaptação não mudam. Cada paciente tem no máximo
    um *caso* aberto, aberto pelo primeiro alarme (ou escalonamento) e fechado
    quando a enfermeira o avalia como estável ou o médico revisa o paciente.

    Antes de ``use_norms``, defina ``pathway_cfg`` (ver ``configure_pathway``).
    """

    pathway_cfg: dict[str, Any]

    def configure_pathway(self, nurses: int = 2, nurse_capacity: int = 2, physician_capacity: int = 2) -> None:
        self.pathway_cfg = {"nurses": nurses, "nurse_capacity": nurse_capacity,
                            "physician_capacity": physician_capacity}

    # --- montagem -----------------------------------------------------------
    def use_norms(self, kb: NormKnowledgeBase, detection: float | dict[str, float] = 1.0) -> NormMonitor:
        for norm in pathway_norms():
            kb.add(norm)
        monitor = super().use_norms(kb, detection)  # type: ignore[misc]
        cfg = getattr(self, "pathway_cfg", None) or {}
        if not cfg:
            self.configure_pathway()
            cfg = self.pathway_cfg
        ids = sorted(self.patients, key=lambda x: int(x[1:]))  # type: ignore[attr-defined]
        n = cfg["nurses"]
        self.nurse_of = {pid: f"n{1 + i * n // len(ids)}" for i, pid in enumerate(ids)}
        self.cases: list[dict[str, Any]] = []
        self.open_case: dict[str, dict[str, Any]] = {}
        self.pathway_log: list[tuple[int, str, str, str]] = []
        for k in range(1, n + 1):
            self.register(NurseAgent(f"n{k}", cfg["nurse_capacity"]))  # type: ignore[attr-defined]
        self.register(PhysicianAgent("dr1", cfg["physician_capacity"]))  # type: ignore[attr-defined]
        self.register(EscalationSystem("EscalationSystem"))  # type: ignore[attr-defined]
        return monitor

    # --- casos ----------------------------------------------------------------
    def _new_case(self, pid: str, it: int, reading_it: int, alarm_it: int | None) -> dict[str, Any]:
        case = {"patient": pid, "opened": it, "reading_iteration": reading_it, "alarm_iteration": alarm_it,
                "true": self.patients[pid].in_episode(reading_it),  # type: ignore[attr-defined]
                "alarms": 0, "acknowledged": False, "ack_at": None, "assessed": False, "assessment": None,
                "escalated": False, "escalated_at": None, "route": None, "reviewed": False,
                "reviewed_at": None, "closed_at": None}
        self.cases.append(case)
        self.open_case[pid] = case
        return case

    def _close(self, case: dict[str, Any], it: int) -> None:
        case["closed_at"] = it
        self.open_case.pop(case["patient"], None)

    def apply(self, action: Action) -> None:
        pathway = action.type in PATHWAY_ACTIONS and (action.type != "assess" or action.data.get("pathway"))
        if not pathway:
            super().apply(action)  # type: ignore[misc]
            if action.type == "alert":
                pid, it = action.data["subject"], action.iteration
                case = self.open_case.get(pid)
                if case is None:
                    alarm = self.alarm(pid, it)  # type: ignore[attr-defined]
                    case = self._new_case(pid, it, alarm["reading_iteration"], it)
                elif case["alarm_iteration"] is None:
                    case["alarm_iteration"] = it
                case["alarms"] += 1
            return
        Environment.apply(self, action)  # type: ignore[arg-type]
        pid, it = action.data["subject"], action.iteration
        case = self.open_case.get(pid)
        if action.type == "escalate" and case is None:
            case = self._new_case(pid, it, it, None)
        if case is None:  # o caso já foi fechado nesta rodada: a ação não tem efeito
            return
        self.pathway_log.append((it, action.type, action.agent, pid))
        if action.type == "acknowledge" and not case["acknowledged"]:
            case.update(acknowledged=True, ack_at=it)
        elif action.type == "assess" and not case["assessed"]:
            case.update(assessed=True, assessment=action.data["assessment"])
            if action.data["assessment"] != "deteriorating" and not case["escalated"]:
                self._close(case, it)
        elif action.type == "escalate" and not case["escalated"]:
            case.update(escalated=True, escalated_at=it, route=action.data.get("route"))
        elif action.type == "review" and case["escalated"] and not case["reviewed"]:
            case.update(reviewed=True, reviewed_at=it)
            self._close(case, it)

    def facts(self) -> list[dict[str, Any]]:
        out = []
        it = self.iteration  # type: ignore[attr-defined]
        for fact in super().facts():  # type: ignore[misc]
            pid = fact["id"]
            case = self.open_case.get(pid)
            recent = any(c["patient"] == pid and c["reviewed_at"] is not None
                         and it - c["reviewed_at"] < REVIEW_COOLDOWN for c in self.cases[-50:])
            fact = {**fact, "nurse": self.nurse_of[pid], "physician": "dr1",
                    "alarm_open": case is not None and case["alarm_iteration"] is not None,
                    "acknowledged": bool(case and case["acknowledged"]),
                    "assessed": bool(case and case["assessed"]),
                    "assessment": case["assessment"] if case else None,
                    "escalated": bool(case and case["escalated"]) or (case is None and recent),
                    "reviewed": bool(case and case["reviewed"]),
                    "unacked_for": (it - case["opened"]) if case and case["alarm_iteration"] is not None
                    and not case["acknowledged"] else 0}
            out.append(fact)
        return out

    # --- métricas -------------------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        m = super().metrics()  # type: ignore[misc]
        events = self.monitor.events if self.monitor else []  # type: ignore[attr-defined]
        viol = lambda nid: sum(1 for e in events if e.kind == "violation" and e.norm_id == nid)  # noqa: E731
        cases = self.cases
        t_end = self.iteration  # type: ignore[attr-defined]
        acks = [c["ack_at"] - c["opened"] for c in cases if c["ack_at"] is not None]
        routes = {r: sum(1 for c in cases if c["route"] == r) for r in ("deterioration", "unacknowledged", "critical")}
        # episódios: primeira revisão médica do paciente dentro da janela do episódio
        reviewed, review_lat = 0, []
        for pid, pat in self.patients.items():  # type: ignore[attr-defined]
            if pat.onset is None or pat.onset > t_end:
                continue
            hits = [it for it, kind, _, subj in self.pathway_log
                    if kind == "review" and subj == pid and pat.onset <= it <= pat.onset + pat.duration]
            if hits:
                reviewed += 1
                review_lat.append(min(hits) - pat.onset)
        cfg = self.pathway_cfg
        nurse_actions = sum(1 for e in self.pathway_log if e[2].startswith("n"))
        m.update({
            "cases": len(cases),
            "false_cases": sum(1 for c in cases if not c["true"]),
            "nurse_actions": nurse_actions,
            "nurse_utilisation": round(nurse_actions / (cfg["nurses"] * cfg["nurse_capacity"] * t_end), 3),
            "missed_acks": viol("PATH-ACK"),
            "mean_ack_delay": round(statistics.mean(acks), 2) if acks else None,
            "missed_assessments": viol("PATH-ASSESS"),
            "missed_escalations": viol("PATH-ESC-DET"),
            "missed_reviews": viol("PATH-RESPOND"),
            "escalations": sum(routes.values()),
            **{f"escalations_{r}": v for r, v in routes.items()},
            "false_escalations": sum(1 for c in cases if c["escalated"] and not c["true"]),
            "episodes_reviewed": reviewed,
            "review_sensitivity": round(reviewed / m["episodes"], 3) if m["episodes"] else None,
            "time_to_review": round(statistics.mean(review_lat), 2) if review_lat else None,
            "regimented_violations": viol("PATH-ESC-UNACK") + viol("PATH-ESC-CRIT"),
        })
        return m


class PathwayICUEnv(PathwayMixin, ICUEnv):
    """UTI sintética com a trilha."""


def _pending(agent: Agent) -> list:
    env = agent.env
    assert env is not None and env.monitor is not None
    return env.monitor.pending_for(agent)


PRIORITY = {"PATH-ESC-DET": 0, "PATH-ASSESS": 1, "PATH-ACK": 2}


class NurseAgent(Agent):
    """Enfermeira com capacidade limitada: até ``capacity`` ações de trilha por
    iteração, das obrigações designadas a ela, por prioridade (escalonar >
    avaliar > reconhecer) e prazo. A avaliação usa o NEWS2 sobre a leitura e os
    achados do alarme, como o agente de decisão do cenário original."""

    def __init__(self, agent_id: str, capacity: int) -> None:
        super().__init__(agent_id, "nurse")
        self.capacity = capacity

    def analyze_and_plan(self, p: Perception) -> list[Action]:
        env = self.env
        assert isinstance(env, PathwayMixin)
        todo = sorted((ob for ob in _pending(self) if ob.norm.id in PRIORITY),
                      key=lambda ob: (PRIORITY[ob.norm.id], ob.due, ob.subject))
        actions, seen = [], set()
        for ob in todo:
            if len(actions) >= self.capacity:
                break
            if (ob.norm.id, ob.subject) in seen:
                continue
            seen.add((ob.norm.id, ob.subject))
            if ob.norm.id == "PATH-ACK":
                actions.append(Action(self.id, "acknowledge", {"subject": ob.subject}))
            elif ob.norm.id == "PATH-ASSESS":
                actions.append(Action(self.id, "assess", {"subject": ob.subject, "pathway": True,
                                                          "assessment": self._assess(ob.subject, p.iteration)}))
            else:
                actions.append(Action(self.id, "escalate", {"subject": ob.subject, "route": "deterioration"}))
        return actions

    def _assess(self, pid: str, iteration: int) -> str:
        env = self.env
        assert isinstance(env, PathwayMixin) and isinstance(env, ICUEnv)
        case = env.open_case.get(pid)
        alarm = env.alarm(pid, case["alarm_iteration"]) if case and case["alarm_iteration"] else None
        if alarm is not None:
            vitals, findings = alarm["trigger_vitals"], alarm["findings"]
        else:
            vitals, findings = env.current[pid], env._bedside_findings(pid, iteration - 1 or 1)
        score = news_score(vitals, env.patients[pid].profile, findings)
        return "deteriorating" if score >= NEWS_THRESHOLD else "stable"


class PhysicianAgent(Agent):
    """Médico: revisa até ``capacity`` pacientes escalonados por iteração."""

    def __init__(self, agent_id: str, capacity: int) -> None:
        super().__init__(agent_id, "physician")
        self.capacity = capacity

    def analyze_and_plan(self, p: Perception) -> list[Action]:
        todo = sorted((ob for ob in _pending(self) if ob.norm.id == "PATH-RESPOND"), key=lambda ob: (ob.due, ob.subject))
        return [Action(self.id, "review", {"subject": ob.subject}) for ob in todo[: self.capacity]]


class EscalationSystem(Agent):
    """Parte do papel Alerting que executa os escalonamentos regimentados."""

    ROUTES = {"PATH-ESC-UNACK": "unacknowledged", "PATH-ESC-CRIT": "critical"}

    def __init__(self, agent_id: str) -> None:
        super().__init__(agent_id, "alerting")

    def analyze_and_plan(self, p: Perception) -> list[Action]:
        out: dict[str, str] = {}
        for ob in _pending(self):
            if ob.norm.id in self.ROUTES and ob.subject not in out:
                out[ob.subject] = self.ROUTES[ob.norm.id]
        return [Action(self.id, "escalate", {"subject": pid, "route": r}) for pid, r in sorted(out.items())]


def run_pathway(seed: int = 0, adaptive: bool = True, patients: int = 12, iterations: int = 120,
                nurses: int = 2, nurse_capacity: int = 2, physician_capacity: int = 2,
                env: ICUEnv | None = None, llm: Any = None, validator_llm: Any = None,
                **kwargs: Any) -> ICURun:
    """UTI com a trilha. Sem ``llm``, só componentes determinísticos (sem custo).
    ``llm``: LLM do recomendador de normas; ``validator_llm``: LLM do validador
    (o estágio determinístico do validador roda sempre antes dele). O agente de
    decisão e os agentes da trilha são sempre determinísticos.
    ``env``: um ambiente com ``PathwayMixin`` já montado (ex.: Pulse)."""
    if env is None:
        env = PathwayICUEnv(make_patients(patients, iterations, seed), seed=seed)
    assert isinstance(env, PathwayMixin)
    env.configure_pathway(nurses, nurse_capacity, physician_capacity)
    return run_icu(llm=llm, adaptive=adaptive, seed=seed, iterations=iterations, env=env,
                   decision_llm=None, validator_llm=validator_llm, **kwargs)
