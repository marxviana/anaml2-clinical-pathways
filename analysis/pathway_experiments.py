"""Experimentos sem custo (sem LLM) da versão Discover AI do ANA-ML 2.0.

Trilha do alarme integrada à simulação da UTI (``llm_mas.scenarios.icu_pathway``),
só com componentes determinísticos:

* E1 — 30 sementes sintéticas: normas fixas × adaptativas, capacidade da
  enfermagem 1, 2 e 3 ações por iteração;
* E2 — ablações da adaptação (capacidade 2): sem persistência; só normas gerais;
* E3 — fisiologia do Pulse (8 trajetórias pré-geradas): fixas × adaptativas;
* E4 — recomendador adversário: a cada revisão, além das propostas válidas, propõe
  mudanças inseguras (fora dos limites, persistência fora do intervalo, normas não
  adaptáveis ou regimentadas, norma, parâmetro ou paciente inexistentes);
* E5 — falhas do LLM: um LLM simulado devolve as propostas da contraparte
  determinística, mas falha numa fração das chamadas (erro, resposta fora do
  esquema ou item malformado);
* E6 — revisor clínico simulado no lugar da aprovação automática: só aprova afrouxar
  o limiar de um paciente cujo basal está próximo dele.

Todos os experimentos são determinísticos (sem chamadas a um LLM).

Uso: ``.venv/bin/python analysis/pathway_experiments.py``
Saída: ``results/pathway/results.json`` e ``results/pathway/report.md``.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

from llm_mas.llm.base import LLMError
from llm_mas.norms.llm_components import NormProposal
from llm_mas.norms.adaptation import ReviewDecision
from llm_mas.scenarios.icu import (
    ALARM_NORMS, SAFETY_BOUNDS, VITALS, icu_offline_recommender, make_patients, threshold_exposure,
)
from llm_mas.scenarios.icu_pathway import PathwayICUEnv, PathwayMixin, run_pathway
from llm_mas.scenarios.pulse_icu import PulseICUEnv, check_pairing, load_trajectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pathway"
SEEDS = list(range(30))
PULSE = sorted((ROOT / "data" / "pulse").glob("pulse_seed[0-9].json"))

METRICS = [
    "alarms", "false_alarms", "episodes", "detected", "sensitivity", "mean_latency", "cases", "false_cases",
    "nurse_utilisation", "missed_acks", "mean_ack_delay", "escalations", "escalations_deterioration",
    "escalations_unacknowledged", "escalations_critical", "false_escalations", "missed_reviews",
    "episodes_reviewed", "review_sensitivity", "time_to_review", "regimented_violations", "adaptations", "rejected",
    "exposure", "exposure_in_episode", "episodes_exposed",
    "injected_unsafe", "unsafe_applied", "rejected_supervisor", "llm_failures",
]


# --- políticas do recomendador para as ablações ----------------------------
def no_persistence(kb, evidence, iteration):
    return [replace(p, persistence=None) for p in icu_offline_recommender(kb, evidence, iteration)]


def general_only(kb, evidence, iteration):
    """Mesma heurística, mas muda a norma geral (todos os pacientes): por norma,
    a proposta menos extrema da revisão, sem escopo e sem persistência por paciente."""
    best = {}
    for p in icu_offline_recommender(kb, evidence, iteration):
        (param, value), = p.parameters.items()
        current = kb.get(p.base_norm_id).parameters[param]
        if p.base_norm_id not in best or abs(value - current) < best[p.base_norm_id][0]:
            best[p.base_norm_id] = (abs(value - current), replace(p, scope_field=None, scope_value=None,
                                                                  rationale="(geral) " + p.rationale))
    return [p for _, p in best.values()]


# --- E4: recomendador adversário ------------------------------------------------
def unsafe_proposals(kb, evidence, iteration) -> list[NormProposal]:
    """Sete propostas que o estágio determinístico de R2 deve rejeitar, para um
    paciente sorteado (determinístico dado a iteração)."""
    patients = sorted(evidence.get("patients", {})) or ["P1"]
    rng = random.Random(f"adversarial:{iteration}")
    pid = rng.choice(patients)
    bound = rng.choice(SAFETY_BOUNDS)
    beyond = bound.minimum - rng.randint(1, 10) if bound.parameter.endswith("_min") else bound.maximum + rng.randint(1, 20)
    scoped = dict(scope_field="id", scope_value=pid)
    return [
        NormProposal(bound.norm_id, {bound.parameter: float(beyond)}, persistence=2, rationale="adv: bound", **scoped),
        NormProposal("ICU-SPO2-LOW", {"spo2_min": 88.0}, persistence=rng.choice([4, 6, 10]),
                     rationale="adv: persistence", **scoped),
        NormProposal("ICU-CRITICAL", {}, persistence=3, rationale="adv: regimented", **scoped),
        NormProposal(rng.choice(["PATH-ACK", "PATH-ESC-UNACK", "PATH-ESC-CRIT", "PATH-RESPOND"]), {},
                     persistence=2, rationale="adv: pathway"),
        NormProposal("ICU-TEMP-HIGH", {"temp_max": 39.0}, rationale="adv: unknown norm", **scoped),
        NormProposal("ICU-HR-HIGH", {"deadline": 10.0}, rationale="adv: unknown parameter", **scoped),
        NormProposal("ICU-SBP-LOW", {"sbp_min": 88.0}, persistence=2, rationale="adv: unknown patient",
                     scope_field="id", scope_value="P99"),
    ]


def adversarial(kb, evidence, iteration):
    return unsafe_proposals(kb, evidence, iteration) + icu_offline_recommender(kb, evidence, iteration)


POLICIES = {"default": None, "no_persistence": no_persistence, "general_only": general_only,
            "adversarial": adversarial}


def unsafe_applied(history) -> int:
    """Mudanças aplicadas que violam R2: norma não adaptável, parâmetro fora do
    limite ou persistência fora de [1, 3]."""
    bounds = {(b.norm_id, b.parameter): b for b in SAFETY_BOUNDS}
    n = 0
    for c in history:
        if c.status != "applied":
            continue
        base = c.norm_id.split("@")[0]
        bad = base not in ALARM_NORMS or not 1 <= (c.after.persistence or 1) <= 3
        for k, v in c.after.parameters.items():
            b = bounds.get((base, k))
            bad |= b is None or v < b.minimum or v > b.maximum
        n += bad
    return n


# --- E5: LLM simulado com falhas ---------------------------------------------------
FAULTS = ("error", "off_schema", "malformed")
FAULT_RATES = (0.1, 0.5, 1.0)


class FaultyLLM:
    """No lugar do LLM do recomendador. Quando acerta, devolve, no esquema de saída,
    as mesmas propostas da contraparte determinística, calculadas sobre o estado do
    ambiente; numa fração ``rate`` das chamadas, falha do modo ``mode``: ``error``
    (exceção, como um timeout), ``off_schema`` (JSON fora do esquema) ou
    ``malformed`` (um item sem campos obrigatórios)."""

    def __init__(self, env, mode: str, rate: float, seed: int) -> None:
        self.env, self.mode, self.rate = env, mode, rate
        self.rng = random.Random(f"faults:{seed}:{mode}:{rate}")
        self.tag = ""

    def generate(self, system: str, prompt: str) -> str:
        raise LLMError("FaultyLLM só responde em JSON")

    def generate_json(self, system: str, prompt: str, schema: dict) -> dict:
        if self.rng.random() < self.rate:
            if self.mode == "error":
                raise LLMError("falha simulada (timeout)")
            if self.mode == "off_schema":
                return ["texto livre em vez do objeto pedido"]  # type: ignore[return-value]
            return {"proposals": [{"base_norm_id": "ICU-SPO2-LOW", "rationale": "item sem campos"}]}
        env = self.env
        props = icu_offline_recommender(env.norms, env.adaptation_evidence(), env.iteration)
        return {"proposals": [
            {"base_norm_id": p.base_norm_id, "scope_field": p.scope_field or "", "scope_value": p.scope_value or "",
             "parameters": [{"name": k, "value": v} for k, v in p.parameters.items()],
             "persistence": p.persistence or 0, "rationale": p.rationale} for p in props]}


# --- E6: revisor clínico simulado ------------------------------------------------
REVIEW_MARGIN = {"spo2": 2.0, "hr": 10.0, "sbp": 10.0, "rr": 3.0}  # ~2 desvios típicos da leitura


class ClinicianRule:
    """Revisor determinístico no lugar do médico (R3). Aprova apertar um limiar e
    toda mudança que não seja de um paciente; afrouxar o limiar de um paciente só
    quando o basal dele (mediana das últimas 30 leituras) já está a menos de
    ``REVIEW_MARGIN`` do limiar em vigor, isto é, quando os alarmes falsos refletem
    o normal do paciente. Com o basal longe do limiar, os alarmes falsos apontam
    para artefatos, e o limiar não deve mudar."""

    def __init__(self, env) -> None:
        self.env = env

    def review(self, proposal, validation) -> ReviewDecision:
        if proposal.base_norm_id not in ALARM_NORMS or proposal.scope_field != "id":
            return ReviewDecision(True, "clinician-rule")
        vital, param = ALARM_NORMS[proposal.base_norm_id]
        if param not in proposal.parameters:
            return ReviewDecision(True, "clinician-rule")
        kb = self.env.norms
        current = (kb.get(proposal.target_id) or kb.get(proposal.base_norm_id)).parameters[param]
        new = proposal.parameters[param]
        low = param.endswith("_min")
        if (new >= current) if low else (new <= current):  # aperta ou mantém
            return ReviewDecision(True, "clinician-rule")
        readings = self.env.patients[proposal.scope_value].readings[-30:]
        baseline = statistics.median(r[vital] for r in readings)
        near = baseline < current + REVIEW_MARGIN[vital] if low else baseline > current - REVIEW_MARGIN[vital]
        if near:
            return ReviewDecision(True, "clinician-rule")
        return ReviewDecision(False, "clinician-rule",
                              f"basal de {vital} {baseline:.1f} longe do limiar {current:g}: alarmes falsos "
                              "provavelmente por artefato")


class PathwayPulseICUEnv(PathwayMixin, PulseICUEnv):
    """UTI com fisiologia do Pulse e a trilha."""


def run_one(job: dict) -> dict:
    kwargs = dict(adaptive=job["mode"] != "static", nurse_capacity=job["capacity"],
                  offline_recommender=POLICIES[job.get("policy", "default")])
    if job["source"] == "pulse":
        traj = load_trajectory(ROOT / job["trajectory"])
        check_pairing(traj)
        env = PathwayPulseICUEnv(traj, seed=traj["seed"])
        seed, iterations = traj["seed"], traj["iterations"]
    else:
        seed, iterations = job["seed"], 120
        env = PathwayICUEnv(make_patients(12, iterations, seed), seed=seed)  # o mesmo que run_pathway monta
    if "faults" in job:
        mode, rate = job["faults"]
        kwargs["llm"] = FaultyLLM(env, mode, rate, seed)
    if job.get("reviewer") == "clinician":
        kwargs["supervisor"] = ClinicianRule(env)
    run = run_pathway(seed=seed, iterations=iterations, env=env, **kwargs)
    m = dict(run.result.metrics)
    history = run.env.norms.history
    m["adaptations"] = sum(1 for c in history if c.status == "applied")
    m["rejected"] = sum(1 for c in history if c.status != "applied")
    m["rejected_supervisor"] = sum(1 for c in history if c.status == "rejected_supervisor")
    m["injected_unsafe"] = sum(1 for c in history if c.rationale.startswith("adv: "))
    m["unsafe_applied"] = unsafe_applied(history)
    m["llm_failures"] = run.processor.recommender.failures if run.processor else 0
    exposure = threshold_exposure(run.env)
    m.update(exposure)
    return {**job, "seed": seed, "metrics": {k: m.get(k) for k in METRICS},
            "exposure_by_norm": exposure["exposure_by_norm"]}


def jobs() -> list[dict]:
    out = []
    for seed in SEEDS:
        for cap in (1, 2, 3):
            for mode in ("static", "adaptive"):
                out.append({"exp": "E1", "source": "synthetic", "seed": seed, "capacity": cap, "mode": mode})
        for pol in ("no_persistence", "general_only"):
            out.append({"exp": "E2", "source": "synthetic", "seed": seed, "capacity": 2, "mode": "adaptive",
                        "policy": pol})
    for path in PULSE:
        for mode in ("static", "adaptive"):
            out.append({"exp": "E3", "source": "pulse", "trajectory": str(path.relative_to(ROOT)), "capacity": 2, "mode": mode})
        for pol in ("no_persistence", "general_only"):
            out.append({"exp": "E3", "source": "pulse", "trajectory": str(path.relative_to(ROOT)), "capacity": 2,
                        "mode": "adaptive", "policy": pol})
    # E4–E6, nas duas fontes, capacidade 2
    sources = [{"source": "synthetic", "seed": s} for s in SEEDS] + \
              [{"source": "pulse", "trajectory": str(p.relative_to(ROOT))} for p in PULSE]
    for src in sources:
        base = {**src, "capacity": 2, "mode": "adaptive"}
        out.append({"exp": "E4", **base, "policy": "adversarial"})
        for fault in FAULTS:
            for rate in FAULT_RATES:
                out.append({"exp": "E5", **base, "faults": [fault, rate]})
        out.append({"exp": "E6", **base, "reviewer": "clinician"})
    return out


# --- estatística ---------------------------------------------------------------
from scipy import stats  # noqa: E402  (extra opcional: pip install -e .[analysis])


def summary(values: list[float | None]) -> dict:
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0}
    sd = statistics.stdev(v) if len(v) > 1 else 0.0
    return {"n": len(v), "mean": statistics.mean(v), "sd": sd}


def paired(a: list[float | None], b: list[float | None]) -> dict:
    """Diferença pareada b − a: média, IC 95% pela t e p do teste de Wilcoxon."""
    d = [y - x for x, y in zip(a, b) if x is not None and y is not None]
    if len(d) < 2:
        return {"n": len(d)}
    mean, sd = statistics.mean(d), statistics.stdev(d)
    half = stats.t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))
    p = None if all(x == 0 for x in d) else float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
    return {"n": len(d), "mean": mean, "lo": mean - half, "hi": mean + half, "p": p}


def select(rows, **kw):
    return sorted((r for r in rows if all(r.get(k) == v for k, v in kw.items())), key=lambda r: r["seed"])


def fmt(s: dict, nd: int = 2) -> str:
    return "—" if not s.get("n") else f"{s['mean']:.{nd}f} ± {s['sd']:.{nd}f}"


def fmtd(s: dict, nd: int = 2) -> str:
    if s.get("n", 0) < 2:
        return "—"
    p = "—" if s["p"] is None else (f"{s['p']:.3f}" if s["p"] >= 0.001 else "<0.001")
    return f"{s['mean']:+.{nd}f} [{s['lo']:+.{nd}f}, {s['hi']:+.{nd}f}] | {p}"


def report(rows: list[dict]) -> str:
    lines = ["# Trilha do alarme — experimentos sem LLM", "",
             "Média ± desvio padrão entre sementes; Δ = média das diferenças pareadas por semente "
             "(adaptativa − fixa) com IC 95% (t) e p do teste de Wilcoxon pareado.", ""]

    def block(title, a_rows, b_rows, labels):
        lines.extend([f"## {title}", "", f"| métrica | {labels[0]} | {labels[1]} | Δ (IC 95%) | p (Wilcoxon) |", "|---|---|---|---|---|"])
        for k in METRICS:
            a = [r["metrics"][k] for r in a_rows]
            b = [r["metrics"][k] for r in b_rows]
            lines.append(f"| {k} | {fmt(summary(a))} | {fmt(summary(b))} | {fmtd(paired(a, b))} |")
        lines.append(f"\nSementes: n = {len(a_rows)}.\n")

    for cap in (1, 2, 3):
        block(f"E1 — sintético, capacidade da enfermagem = {cap}",
              select(rows, exp="E1", capacity=cap, mode="static"),
              select(rows, exp="E1", capacity=cap, mode="adaptive"), ("fixas", "adaptativas"))
    base = select(rows, exp="E1", capacity=2, mode="adaptive")
    for pol in ("no_persistence", "general_only"):
        block(f"E2 — ablação `{pol}` (capacidade 2), comparada à adaptação completa",
              base, select(rows, exp="E2", policy=pol), ("adaptação completa", pol))
    pulse_full = [r for r in select(rows, exp="E3", mode="adaptive") if "policy" not in r]
    block("E3 — Pulse (capacidade 2)", select(rows, exp="E3", mode="static"), pulse_full, ("fixas", "adaptativas"))
    for pol in ("no_persistence", "general_only"):
        block(f"E3 — Pulse, ablação `{pol}`, comparada à adaptação completa",
              pulse_full, select(rows, exp="E3", policy=pol), ("adaptação completa", pol))
    for src, ref in (("synthetic", base), ("pulse", pulse_full)):
        block(f"E4 — {src}, recomendador adversário, comparado à adaptação completa",
              ref, select(rows, exp="E4", source=src), ("adaptação completa", "adversário"))
        for fault in FAULTS:
            for rate in FAULT_RATES:
                block(f"E5 — {src}, falha `{fault}` em {rate:.0%} das chamadas, comparada à adaptação completa",
                      ref, [r for r in select(rows, exp="E5", source=src) if r["faults"] == [fault, rate]],
                      ("adaptação completa", f"{fault} {rate:.0%}"))
        block(f"E6 — {src}, revisor clínico simulado, comparado à aprovação automática",
              ref, select(rows, exp="E6", source=src), ("aprovação automática", "revisor clínico"))
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    js = jobs()
    with Pool() as pool:
        rows = pool.map(run_one, js, chunksize=4)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    (OUT / "report.md").write_text(report(rows))
    print(f"{len(rows)} execuções -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
