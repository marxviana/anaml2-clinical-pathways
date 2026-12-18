"""PulseICUEnv com trajetórias artificiais (não exige o Pulse instalado)."""

import json

import pytest

from llm_mas.scenarios.icu import make_patients
from llm_mas.scenarios.pulse_icu import PulseICUEnv, check_pairing, run_pulse_icu

BASE = {"stable": (97, 78, 114, 15), "copd": (90, 100, 112, 18),
        "tachycardic": (97, 107, 114, 17), "low_bp": (97, 84, 92, 16)}


def with_state(traj, weak=()):
    """Acrescenta as variáveis de estado do Pulse; pacientes em ``weak`` têm um
    evento que quase não altera a fisiologia."""
    for p in traj["patients"]:
        base = p["vitals"][0]
        for t, row in enumerate(p["vitals"], start=1):
            if p["id"] in weak:
                row.update({k: base[k] + (0.3 if p["onset"] and t >= p["onset"] else 0) for k in VITALS_})
            k = (row["hr"] - base["hr"]) / 3  # estágio da piora (0..10)
            row.update({"pao2": 89 - 3 * k, "paco2": 40 + 0.5 * k, "map": 90 - 2 * k,
                        "ci": 2900 * (1 - 0.03 * k), "tskin": 33 - 0.1 * k})
    return traj


VITALS_ = ("spo2", "hr", "sbp", "rr")


def fake_trajectory(seed=3, n=8, iterations=60):
    patients = []
    for p in make_patients(n, iterations, seed):
        spo2, hr, sbp, rr = BASE[p.profile]
        vitals, truth_end = [], None
        for t in range(1, iterations + 1):
            k = t - p.onset + 1 if p.onset else 0
            sick = 1 <= k <= 15
            drop = min(k, 10) if sick else 0
            vitals.append({"spo2": spo2 - 0.8 * drop, "hr": hr + 3 * drop, "sbp": sbp - 2 * drop, "rr": rr + drop})
        if p.onset:
            truth_end = min(p.onset + 15, iterations + 1)
        patients.append({"id": p.id, "profile": p.profile, "onset": p.onset, "event": "respiratory" if p.onset else None,
                         "vitals": vitals, "truth_end": truth_end})
    return {"seed": seed, "iterations": iterations, "duration": 10, "patients": patients}


def test_episode_duration_comes_from_truth_end():
    traj = fake_trajectory()
    env = PulseICUEnv(traj, seed=traj["seed"])
    sick = [p for p in env.patients.values() if p.onset]
    assert sick and all(p.duration == 15 or p.onset + p.duration == 61 for p in sick)


def test_readings_follow_pulse_plus_noise():
    traj = fake_trajectory()
    env = PulseICUEnv(traj, seed=traj["seed"], noise={"spo2": 0, "hr": 0, "sbp": 0, "rr": 0}, artifact_rate=0)
    env.update(1)
    for pid, reading in env.current.items():
        assert reading == pytest.approx(next(p for p in traj["patients"] if p["id"] == pid)["vitals"][0])


def test_pairing_mismatch_is_rejected():
    traj = fake_trajectory()
    traj["patients"][0]["onset"] = 7
    with pytest.raises(ValueError):
        check_pairing(traj)


def test_truth_comes_from_pulse_state():
    traj = with_state(fake_trajectory())
    sick = [p for p in traj["patients"] if p["onset"]]
    weak = sick[0]["id"]
    traj = with_state(fake_trajectory(), weak={weak})
    env = PulseICUEnv(traj, seed=traj["seed"])
    assert env.patients[weak].onset is None  # evento sem piora relevante não é episódio
    other = env.patients[sick[1]["id"]]
    # a piora (FC +3/estágio) fica relevante quando FC ≥ basal + 20 ou SpO2 ≤ basal − 3...
    assert other.onset is not None and other.onset >= sick[1]["onset"]
    assert env.metrics()["events"] == len(sick)


def test_findings_follow_pulse_state():
    traj = with_state(fake_trajectory(n=12))
    env = PulseICUEnv(traj, seed=traj["seed"], artifact_rate=0)
    for t in range(1, traj["iterations"] + 1):
        env.update(t)
    sick = [p for p in env.patients.values() if p.onset]
    during = [sum(env._bedside_findings(p.id, t).values()) for p in sick for t in range(p.onset + 3, p.onset + p.duration)]
    before = [sum(env._bedside_findings(p.id, t).values()) for p in sick for t in range(11, 19)]
    assert sum(during) / len(during) > sum(before) / len(before) + 1


def test_full_run_deterministic(tmp_path):
    path = tmp_path / "traj.json"
    path.write_text(json.dumps(fake_trajectory()))
    a = run_pulse_icu(path, llm=None).result.metrics
    b = run_pulse_icu(path, llm=None).result.metrics
    assert a == b
    assert "bayes_synthetic_accuracy" in a and "bayes_accuracy" not in a
    assert a["alarms"] > 0 and a["episodes"] > 0
