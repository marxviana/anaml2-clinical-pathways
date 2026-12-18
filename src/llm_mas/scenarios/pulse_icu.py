"""UTI com fisiologia do Pulse Physiology Engine (5º artigo, etapa A: circuito aberto).

As trajetórias são geradas offline por ``tools/pulse/generate.py`` (Python 3.9,
Pulse 4.3.1) para os mesmos pacientes de ``icu.make_patients``: mesmo perfil e
mesmo início do evento de deterioração na mesma semente. Este módulo as reproduz
dentro do ``ICUEnv``. Agentes, normas, alarmes e métricas são os do cenário do
IEEE Access; o que vem do Pulse:

* **leituras**: valor do Pulse + ruído de medição do monitor (``MONITOR_NOISE``),
  com os mesmos artefatos de SpO2 do cenário sintético;
* **verdade** (o paciente está em piora clinicamente relevante?): critério sobre o
  estado verdadeiro do Pulse em relação ao basal do próprio paciente
  (``RELEVANT_CHANGE``). Um evento que não chega a alterar a fisiologia de forma
  relevante não conta como episódio;
* **achados de beira-leito**: a probabilidade de cada achado depende de um escore
  de gravidade calculado sobre o estado do Pulse (``finding_scores``), não do
  estágio de uma rampa sintética.

O teto bayesiano usa o modelo gaussiano do cenário sintético e, portanto, é mal
especificado aqui: é reportado como ``bayes_synthetic_accuracy``.

Trajetórias antigas, sem as variáveis de estado (``pao2``, ``ci``...), usam a
verdade do gerador (``truth_end``) e os achados sintéticos.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

from llm_mas.scenarios.icu import VITALS, ICUEnv, ICURun, Patient, make_patients, run_icu
from llm_mas.scenarios.icu_evidence import ARTIFACT_SIGN, CHRONIC_BASELINE, FINDINGS

# desvio padrão do erro de medição do monitor, por sinal
MONITOR_NOISE = {"spo2": 0.5, "hr": 2.0, "sbp": 3.0, "rr": 1.0}
STATE = ("pao2", "paco2", "map", "ci", "tskin")
BASELINE_WINDOW = 10  # iterações iniciais (nenhum evento começa antes da 20ª)

# piora clinicamente relevante = qualquer desvio abaixo em relação ao basal do paciente
RELEVANT_CHANGE = {
    "spo2": -3.0,  # pontos percentuais
    "hr": +20.0,   # bpm
    "sbp": -15.0,  # mmHg
    "rr": +6.0,    # irpm
    "ci": -0.20,   # fração do índice cardíaco basal
}


def _pos(x: float) -> float:
    return x if x > 0 else 0.0


def clinical_baseline(vitals: list[dict[str, float]]) -> dict[str, float]:
    window = vitals[:BASELINE_WINDOW]
    return {k: statistics.mean(r[k] for r in window) for k in window[0]}


def relevant(row: dict[str, float], base: dict[str, float]) -> bool:
    for k, delta in RELEVANT_CHANGE.items():
        if k not in row:
            continue
        change = (row[k] - base[k]) / base[k] if k == "ci" else row[k] - base[k]
        if (delta < 0 and change <= delta) or (delta > 0 and change >= delta):
            return True
    return False


def truth_window(vitals: list[dict[str, float]], event_onset: int | None,
                 event_end: int | None) -> tuple[int, int] | None:
    """(início, duração) do episódio: do início do evento ao último instante com
    piora relevante antes do retorno ao basal; ``None`` se o evento não alterou a
    fisiologia de forma relevante.

    O episódio começa no evento, e não na primeira piora relevante, para que um
    alarme precoce durante a subida conte como verdadeiro: com o início na piora
    relevante, a hemorragia de P3 (semente 0) teria janela de 2 iterações e os
    alarmes de FC 120–128 da subida contariam como falsos."""
    if event_onset is None:
        return None
    base = clinical_baseline(vitals)
    last = min(event_end or len(vitals) + 1, len(vitals) + 1)
    hits = [t for t in range(event_onset, last) if relevant(vitals[t - 1], base)]
    if not hits:
        return None
    return event_onset, hits[-1] - event_onset + 1


def finding_scores(row: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    """Escore de gravidade (0 = basal; ~1 = alteração clara) que cada achado de
    beira-leito reflete. Perfusão: índice cardíaco e PAM. Sudorese vem da ativação simpática (subida da FC): o
    SweatRate do Pulse é termorregulatório e cai na hemorragia."""
    resp = _pos(row["rr"] - base["rr"]) / 8 + _pos(base["spo2"] - row["spo2"]) / 4 \
        + _pos(row["paco2"] - base["paco2"]) / 8
    # a temperatura da pele fica de fora: no Pulse ela cai 1,3–3,5 °C em 2 h em todos os
    # pacientes, com ou sem evento (deriva térmica do ambiente padrão, não perfusão)
    perf = _pos(1 - row["ci"] / base["ci"]) / 0.2 + _pos(base["map"] - row["map"]) / 15
    symp = _pos(row["hr"] - base["hr"]) / 25
    cns = _pos(65 - row["pao2"]) / 20 + _pos(65 - row["map"]) / 15 + _pos(row["paco2"] - 55) / 10
    return {"dispneia": resp, "sudorese": symp, "consciencia_alterada": cns, "perfusao_lenta": perf,
            "queixa": (resp + perf + symp) / 2}


def finding_probability(name: str, profile: str, score: float) -> float:
    stable, _start, _inc, cap = FINDINGS[name]
    base = CHRONIC_BASELINE.get((profile, name), stable)
    return base + (cap - base) * (1 - math.exp(-score))


def load_trajectory(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    failed = [p["id"] for p in data["patients"] if "error" in p]
    if failed:
        raise ValueError(f"trajetórias sem dados (falha no Pulse): {failed}")
    return data


def check_pairing(trajectory: dict[str, Any]) -> None:
    """Garante que a trajetória tem os mesmos pacientes (perfil e início do evento)
    que o cenário sintético na mesma semente — condição do desenho pareado."""
    n = int(trajectory["patients"][-1]["id"][1:])  # P1..Pn; o gerador pode ter rodado só alguns
    expected = {p.id: (p.profile, p.onset) for p in make_patients(n, trajectory["iterations"], trajectory["seed"])}
    for p in trajectory["patients"]:
        if expected.get(p["id"]) != (p["profile"], p["onset"]):
            raise ValueError(f"{p['id']}: trajetória {(p['profile'], p['onset'])} ≠ make_patients "
                             f"{expected.get(p['id'])} (semente {trajectory['seed']})")


class PulseICUEnv(ICUEnv):
    def __init__(self, trajectory: dict[str, Any], seed: int | None = None, artifact_rate: float = 0.05,
                 confirm_delay: int = 30, provenance: bool = False,
                 noise: dict[str, float] | None = None, findings_evidence: bool = False) -> None:
        self.trajectory = {p["id"]: p["vitals"] for p in trajectory["patients"]}
        self.has_state = all(all(k in p["vitals"][0] for k in STATE) for p in trajectory["patients"])
        self.baseline = {pid: clinical_baseline(v) for pid, v in self.trajectory.items()}
        self.events = {p["id"]: {"type": p.get("event"), "onset": p["onset"], "end": p.get("truth_end")}
                       for p in trajectory["patients"]}
        patients = []
        for p in trajectory["patients"]:
            if self.has_state:
                window = truth_window(p["vitals"], p["onset"], p.get("truth_end"))
                onset, duration = window if window else (None, trajectory["duration"])
            else:
                onset = p["onset"]
                duration = (p["truth_end"] - onset) if onset is not None else trajectory["duration"]
            patients.append(Patient(p["id"], p["profile"], onset, duration=duration))
        super().__init__(patients, seed=seed, artifact_rate=artifact_rate, confirm_delay=confirm_delay,
                         provenance=provenance, findings_evidence=findings_evidence)
        self.noise = MONITOR_NOISE if noise is None else noise
        self.max_iterations = trajectory["iterations"]

    def update(self, iteration: int) -> None:
        self._confirm_outcomes(iteration)
        self.published = {}
        for p in self.patients.values():
            true_state = self.trajectory[p.id][iteration - 1]
            reading = {v: round(self.rng.gauss(true_state[v], self.noise[v]), 1) for v in VITALS}
            reading["spo2"] = min(reading["spo2"], 100.0)
            artifact = self.rng.random() < self.artifact_rate
            if artifact:  # artefato de movimento no oxímetro, como no cenário sintético
                reading["spo2"] = round(self.rng.uniform(85.5, 89.0), 1)
            p.readings.append(reading)
            p.artifacts.append(artifact)
            self.current[p.id] = reading

    def true_state(self, patient_id: str, t: int) -> dict[str, float]:
        """Estado verdadeiro do Pulse na iteração ``t`` (antes do ruído do monitor)."""
        row = self.trajectory[patient_id][t - 1]
        return {v: row[v] for v in VITALS}

    def _bedside_findings(self, patient_id: str, t: int) -> dict[str, bool]:
        """Achados sobre o estado verdadeiro do Pulse na iteração ``t``. Como no
        cenário sintético, o sorteio depende só de (semente, paciente, t)."""
        if not self.has_state:
            return super()._bedside_findings(patient_id, t)
        p = self.patients[patient_id]
        rng = random.Random(f"{self.seed}:bedside:{patient_id}:{t}")
        scores = finding_scores(self.trajectory[patient_id][t - 1], self.baseline[patient_id])
        findings = {name: rng.random() < finding_probability(name, p.profile, scores[name]) for name in FINDINGS}
        findings["sinal_artefato"] = rng.random() < ARTIFACT_SIGN[p.artifacts[t - 1]]
        return findings

    def metrics(self) -> dict[str, Any]:
        m = super().metrics()
        m["bayes_synthetic_accuracy"] = m.pop("bayes_accuracy")
        m["events"] = sum(1 for e in self.events.values() if e["onset"] is not None)
        return m


def run_pulse_icu(trajectory_path: str | Path, seed: int | None = None, confirm_delay: int = 30,
                  provenance: bool = False, findings_evidence: bool = False, **kwargs: Any) -> ICURun:
    """Como ``run_icu``, mas com a fisiologia do Pulse. A semente do ambiente
    (ruído do monitor, artefatos, achados) é a da trajetória, salvo indicação."""
    traj = load_trajectory(trajectory_path)
    check_pairing(traj)
    seed = traj["seed"] if seed is None else seed
    env = PulseICUEnv(traj, seed=seed, confirm_delay=confirm_delay, provenance=provenance,
                      findings_evidence=findings_evidence)
    return run_icu(seed=seed, iterations=traj["iterations"], env=env, **kwargs)
