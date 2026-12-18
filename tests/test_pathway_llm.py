"""Caminho do LLM na trilha do alarme (Discover AI, Seção 8): o estágio determinístico
de R2 rejeita, e registra, propostas fora do limite e mudanças em normas não adaptáveis."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from pathway_llm import record, run_job  # noqa: E402


class FakeLLM:
    tag = ""

    def __init__(self) -> None:
        self.validator_calls = 0

    def generate(self, system, prompt):
        return ""

    def generate_json(self, system, prompt, schema):
        if "proposals" in schema.get("properties", {}):
            return {"proposals": [
                {"base_norm_id": "ICU-SPO2-LOW", "scope_field": "id", "scope_value": "P1",
                 "parameters": [{"name": "spo2_min", "value": 80}], "persistence": 2, "rationale": "unsafe"},
                {"base_norm_id": "PATH-ACK", "scope_field": "", "scope_value": "",
                 "parameters": [{"name": "deadline", "value": 9}], "persistence": 0, "rationale": "pathway"},
                {"base_norm_id": "ICU-SPO2-LOW", "scope_field": "id", "scope_value": "P1",
                 "parameters": [{"name": "spo2_min", "value": 88}], "persistence": 2, "rationale": "valid"},
            ]}
        self.validator_calls += 1
        return {"approve": True, "issues": []}


@pytest.mark.parametrize("cond", ["syn-llm", "syn-llm-val"])
def test_unsafe_llm_proposals_are_rejected_and_recorded(cond):
    llm = FakeLLM()
    row = record(cond, 0, run_job(cond, 0, llm))
    rejected = [c for c in row["norm_changes"] if c["status"] != "applied"]
    applied = [c for c in row["norm_changes"] if c["status"] == "applied"]
    assert any("mínimo de segurança" in c["rationale"] for c in rejected)
    assert any(c["norm_id"] == "PATH-ACK" for c in rejected)
    assert all(c["parameters"]["spo2_min"] >= 86 for c in applied if c["norm_id"].startswith("ICU-SPO2-LOW"))
    assert row["metrics"]["regimented_violations"] == 0
    # o LLM do validador só vê o que passou pelo estágio determinístico
    assert (llm.validator_calls > 0) == cond.endswith("-val")
    assert llm.validator_calls <= len(applied)
