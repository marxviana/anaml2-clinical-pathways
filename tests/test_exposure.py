"""Exposição a risco criada por limiares adaptados (ANA-ML 2.0 / Discover AI, Seção 8)."""

from llm_mas.norms.knowledge_base import NormKnowledgeBase
from llm_mas.norms.llm_components import NormProposal
from llm_mas.scenarios.icu import ICUEnv, Patient, icu_norms, threshold_exposure
from llm_mas.scenarios.icu_pathway import run_pathway


def test_exposure_counts_by_hand():
    # DPOC: SpO2 verdadeira 89,5 fora do episódio; 87,9 / 86,3 / 84,7 nos estágios 1-3 (t = 5, 6, 7);
    # FR verdadeira 25,5 no estágio 3 (cruza rr_max = 25)
    env = ICUEnv([Patient("P1", "copd", onset=5, duration=3)], seed=0)
    kb = NormKnowledgeBase(icu_norms())
    env.use_norms(kb)
    # limiar de SpO2 do paciente baixado para 86 na iteração 2 -> vale a partir de t = 3
    kb.put(NormProposal("ICU-SPO2-LOW", {"spo2_min": 86.0}, persistence=2, scope_field="id",
                        scope_value="P1").build(kb), 2, "teste", "auto")
    # norma geral de FR afrouxada para 26 na iteração 6 -> vale a partir de t = 7
    kb.put(NormProposal("ICU-RR-HIGH", {"rr_max": 26.0}).build(kb), 6, "teste", "auto")
    env.iteration = 8
    out = threshold_exposure(env)
    # expostas: t = 3, 4, 8 (SpO2 89,5 fora do episódio), 5, 6 (SpO2 no episódio), 7 (FR 25,5 no episódio);
    # em t = 7 a SpO2 (84,7) já cruza o limiar adaptado
    assert out["exposure"] == 6
    assert out["exposure_in_episode"] == 3
    assert out["episodes_exposed"] == 1
    assert out["exposure_by_norm"] == {"ICU-SPO2-LOW": 2, "ICU-HR-HIGH": 0, "ICU-SBP-LOW": 0, "ICU-RR-HIGH": 1}


def test_static_norms_have_no_exposure():
    run = run_pathway(seed=0, adaptive=False)
    assert threshold_exposure(run.env)["exposure"] == 0


def test_adaptive_exposure_is_consistent():
    out = threshold_exposure(run_pathway(seed=0, adaptive=True).env)
    assert out["exposure"] > 0
    assert out["exposure_in_episode"] <= out["exposure"]
    # uma iteração pode estar exposta em mais de um sinal
    assert out["exposure_in_episode"] <= sum(out["exposure_by_norm"].values())
