"""Rodada com LLM da versão Discover AI do ANA-ML 2.0: recomendador de normas
realizado por um LLM, com a trilha do alarme (capacidade da enfermagem 2).

Condições (o LLM entra só no recomendador; com ``-val``, também na revisão do
validador, sempre depois do estágio determinístico de R2):

* ``pulse-llm`` / ``pulse-llm-val`` — 8 trajetórias do Pulse (pareadas com o E3);
* ``syn-llm``   / ``syn-llm-val``   — fonte sintética (pareada com o E1, c = 2);
* ``pulse-det-val`` — recomendador determinístico e LLM só na revisão do validador:
  as mesmas propostas do E3, revistas por um LLM (vetaria a mudança da Seção 8.3?).

As referências determinísticas são as de ``pathway_experiments.py``
(``results/pathway/results.json``).

Simulação de custo, sem chamar a API (os componentes recorrem à contraparte
determinística, como numa falha, e o custo é estimado pelos prompts):
    PYTHONPATH=src .venv/bin/python analysis/pathway_llm.py --dry-run

Rodada paga (exige o limite total de custo):
    PYTHONPATH=src .venv/bin/python analysis/pathway_llm.py --max-cost 20

Retomada de uma rodada interrompida (o limite inclui o já pago):
    ... --resume --out results/pathway-llm-AAAAMMDD-HHMMSS --max-cost 20

Relatório de uma rodada já feita: ``--report --out <pasta>``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pathway_experiments import (  # noqa: E402
    METRICS, OUT, PULSE, ROOT, PathwayPulseICUEnv, fmt, fmtd, paired, select, summary,
)

from llm_mas.experiments import DryRunLLM, _guarded, estimate_cost  # noqa: E402
from llm_mas.llm.base import LLMError  # noqa: E402
from llm_mas.llm.claude import PRICES, BudgetExceeded  # noqa: E402
from llm_mas.scenarios.icu import threshold_exposure  # noqa: E402
from llm_mas.scenarios.icu_pathway import run_pathway  # noqa: E402
from llm_mas.scenarios.pulse_icu import check_pairing, load_trajectory  # noqa: E402

MODEL, EFFORT = "claude-opus-5-5", "low"  # os mesmos do estudo complementar (IEEE Access)
CONDITIONS = ["pulse-llm", "syn-llm", "pulse-llm-val", "syn-llm-val", "pulse-det-val"]
PULSE_SEEDS = [int(p.stem.removeprefix("pulse_seed")) for p in PULSE]
SYN_SEEDS = list(range(30))


class AbortRun(BudgetExceeded):
    """Interrompe a rodada (os componentes só deixam passar ``BudgetExceeded``)."""


class CircuitBreaker:
    """Os componentes toleram falhas do LLM recorrendo à contraparte determinística
    (R1), o que esconderia um problema sistêmico: a rodada terminaria com resultados
    iguais aos determinísticos. Aborta no primeiro erro de credencial, conexão ou
    HTTP 4xx, e quando as falhas pontuais passam de ``max_per_run`` numa execução ou
    de ``max_total`` na rodada."""

    FATAL = ("credenciais inválidas", "falha de conexão", "erro da API (400)", "erro da API (401)",
             "erro da API (403)", "erro da API (404)")

    def __init__(self, llm, max_per_run: int = 3, max_total: int = 10) -> None:
        self.llm, self.max_per_run, self.max_total = llm, max_per_run, max_total
        self.failures: list[str] = []

    @property
    def tag(self) -> str:
        return getattr(self.llm, "tag", "")

    @tag.setter
    def tag(self, value: str) -> None:
        self.llm.tag = value

    def usage(self):
        return self.llm.usage()

    def failures_in(self, tag: str) -> int:
        return sum(f.startswith(f"{tag}: ") for f in self.failures)

    def _guard(self, call):
        try:
            return call()
        except BudgetExceeded:
            raise
        except LLMError as exc:
            self.failures.append(f"{self.tag}: {exc}")
            if any(k in str(exc) for k in self.FATAL):
                raise AbortRun(f"erro sistêmico na API, rodada abortada: {exc}") from exc
            if self.failures_in(self.tag) > self.max_per_run or len(self.failures) > self.max_total:
                raise AbortRun(f"{len(self.failures)} falhas do LLM, rodada abortada: {self.failures}") from exc
            raise

    def generate(self, system: str, prompt: str) -> str:
        return self._guard(lambda: self.llm.generate(system, prompt))

    def generate_json(self, system: str, prompt: str, schema: dict) -> dict:
        return self._guard(lambda: self.llm.generate_json(system, prompt, schema))


def check_api_for_free(model: str) -> int:
    """Confere chave e modelo pelo endpoint de contagem de tokens, que não é cobrado."""
    import anthropic

    r = anthropic.Anthropic().messages.count_tokens(
        model=model, system="teste", messages=[{"role": "user", "content": "ok"}])
    return r.input_tokens


def run_job(cond: str, seed: int, llm):
    validator_llm = llm if cond.endswith("-val") else None
    recommender_llm = None if "-det-" in cond else llm
    kwargs = dict(adaptive=True, nurse_capacity=2, llm=recommender_llm, validator_llm=validator_llm)
    if cond.startswith("pulse"):
        traj = load_trajectory(ROOT / "data" / "pulse" / f"pulse_seed{seed}.json")
        check_pairing(traj)
        env = PathwayPulseICUEnv(traj, seed=traj["seed"])
        return run_pathway(seed=traj["seed"], iterations=traj["iterations"], env=env, **kwargs)
    return run_pathway(seed=seed, **kwargs)


def record(cond: str, seed: int, run) -> dict:
    m = dict(run.result.metrics)
    history = run.env.norms.history
    m["adaptations"] = sum(1 for c in history if c.status == "applied")
    m["rejected"] = sum(1 for c in history if c.status != "applied")
    exposure = threshold_exposure(run.env)
    m.update(exposure)
    changes = [{"iteration": c.iteration, "norm_id": c.norm_id, "status": c.status, "approved_by": c.approved_by,
                "parameters": c.after.parameters if c.after else None,
                "persistence": c.after.persistence if c.after else None, "rationale": c.rationale}
               for c in history]
    p = run.processor
    return {"condition": cond, "seed": seed, "metrics": {k: m.get(k) for k in METRICS},
            "exposure_by_norm": exposure["exposure_by_norm"], "norm_changes": changes,
            "component_fallbacks": {"recommender": p.recommender.failures, "validator": p.validator.failures}}


def load_runs(path: Path) -> dict[tuple[int, str], dict]:
    """Última linha sem erro de cada (semente, condição); ignora linha cortada."""
    out: dict[tuple[int, str], dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in row:
                out[(row["seed"], row["condition"])] = row
    return out


def spent_in_transcript(path: Path) -> tuple[int, int, int]:
    """(chamadas, tokens de entrada, tokens de saída) já pagos numa rodada interrompida."""
    calls = tin = tout = 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            calls, tin, tout = calls + 1, tin + t["input_tokens"], tout + t["output_tokens"]
    return calls, tin, tout


def seeds_for(cond: str, syn_seeds: list[int]) -> list[int]:
    return PULSE_SEEDS if cond.startswith("pulse") else syn_seeds


def run(conditions: list[str], syn_seeds: list[int], llm, out: Path, resume: bool = False, log=print) -> None:
    out.mkdir(parents=True, exist_ok=True)
    runs = out / "runs.jsonl"
    if runs.exists() and runs.stat().st_size and not resume:
        raise FileExistsError(f"{runs} já tem resultados; use --resume ou outro --out (nada foi apagado)")
    skip = set(load_runs(runs)) if resume else set()
    with open(runs, "a" if resume else "w", encoding="utf-8") as f:
        for cond in conditions:
            for s in seeds_for(cond, syn_seeds):
                if (s, cond) in skip:
                    log(f"{cond} semente {s}: já concluída, pulando")
                    continue
                tag = f"icu/seed{s}/{cond}"
                llm.tag = tag
                fb_before = getattr(getattr(llm, "llm", llm), "fallback_calls", 0)
                row = _guarded(lambda: record(cond, s, run_job(cond, s, llm)))
                row.setdefault("condition", cond)
                row.setdefault("seed", s)
                if isinstance(llm, CircuitBreaker):
                    row["llm_call_failures"] = llm.failures_in(tag)
                    row["fallback_model_calls"] = getattr(llm.llm, "fallback_calls", 0) - fb_before
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                f.flush()
                if "error" in row:
                    log(f"{cond} semente {s}: ERRO {row['error']}")
                else:
                    mm = row["metrics"]
                    cost = llm.usage().get("estimated_cost_usd", 0) if hasattr(llm, "usage") else 0
                    log(f"{cond} semente {s}: alarmes falsos {mm['false_alarms']}, detectados "
                        f"{mm['detected']}/{mm['episodes']}, mudanças {mm['adaptations']}, "
                        f"rejeitadas {mm['rejected']}, custo até aqui US$ {cost}")


# --- relatório ----------------------------------------------------------------
def report(out: Path) -> str:
    runs = load_runs(out / "runs.jsonl")
    det = json.loads((OUT / "results.json").read_text())
    reference = {"pulse": [r for r in select(det, exp="E3", mode="adaptive") if "policy" not in r],
                 "syn": select(det, exp="E1", capacity=2, mode="adaptive")}
    fixed = {"pulse": select(det, exp="E3", mode="static"), "syn": select(det, exp="E1", capacity=2, mode="static")}
    lines = ["# Trilha do alarme com LLM no recomendador", "",
             f"Modelo {MODEL}, esforço {EFFORT}. Δ = média das diferenças pareadas por semente com IC 95% (t) "
             "e p de Wilcoxon.", ""]
    for cond in CONDITIONS:
        rows = sorted((r for (s, c), r in runs.items() if c == cond), key=lambda r: r["seed"])
        if not rows:
            continue
        src = cond.split("-")[0]
        seeds = {r["seed"] for r in rows}
        ref = [r for r in reference[src] if r["seed"] in seeds]
        fx = [r for r in fixed[src] if r["seed"] in seeds]
        lines += [f"## {cond} (n = {len(rows)})", "",
                  "| métrica | fixas | determinística | LLM | Δ LLM − determinística | p |", "|---|---|---|---|---|---|"]
        for k in METRICS:
            a, b, f0 = ([r["metrics"][k] for r in rs] for rs in (ref, rows, fx))
            lines.append(f"| {k} | {fmt(summary(f0))} | {fmt(summary(a))} | {fmt(summary(b))} | {fmtd(paired(a, b))} |")
        tot = lambda rs, k: sum(r["metrics"][k] for r in rs)  # noqa: E731
        lines += ["", f"Episódios detectados: fixas {tot(fx, 'detected')}/{tot(fx, 'episodes')}, determinística "
                  f"{tot(ref, 'detected')}/{tot(ref, 'episodes')}, LLM {tot(rows, 'detected')}/{tot(rows, 'episodes')}; "
                  f"expostos: determinística {tot(ref, 'episodes_exposed')}, LLM {tot(rows, 'episodes_exposed')}.",
                  f"Falhas do LLM (contraparte determinística assumiu): "
                  f"{sum(r['component_fallbacks']['recommender'] for r in rows)} no recomendador, "
                  f"{sum(r['component_fallbacks']['validator'] for r in rows)} no validador; "
                  f"respostas de outro modelo: {sum(r.get('fallback_model_calls', 0) for r in rows)}.", ""]
        rejected = [(r["seed"], c) for r in rows for c in r["norm_changes"] if c["status"] != "applied"]
        if rejected:
            lines += ["Propostas rejeitadas:", ""]
            lines += [f"- semente {s}, it. {c['iteration']}, {c['norm_id']} {c['parameters']} "
                      f"(persistência {c['persistence']}): {c['status']} — {c['rationale']}" for s, c in rejected]
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["pulse-llm"], choices=CONDITIONS)
    ap.add_argument("--syn-seeds", type=int, nargs="+", default=SYN_SEEDS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-cost", type=float, help="limite TOTAL em US$ (obrigatório na rodada paga)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report", action="store_true", help="só gera o relatório de --out")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.report:
        out = Path(a.out)
        (out / "report.md").write_text(report(out))
        print(f"relatório em {out / 'report.md'}")
        return
    if not a.dry_run and a.max_cost is None:
        sys.exit("rodada paga exige --max-cost")
    if a.resume and not a.out:
        sys.exit("--resume exige --out")
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    out = Path(a.out or ROOT / "results" / ("pathway-llm-dry-run" if a.dry_run else f"pathway-llm-{stamp}"))
    if a.dry_run:
        llm = DryRunLLM()
    else:
        from llm_mas.llm import make_llm

        _load_env(ROOT / ".env")
        print(f"API ok (checagem gratuita): {check_api_for_free(MODEL)} tokens de teste em {MODEL}")
        client = make_llm("claude", model=MODEL, effort=EFFORT, max_cost=a.max_cost,
                          transcript=out / "transcript.jsonl")
        if a.resume:
            client.calls, client.input_tokens, client.output_tokens = spent_in_transcript(out / "transcript.jsonl")
            print(f"retomando: já pagos US$ {client.cost:.2f}; restam US$ {max(0.0, a.max_cost - client.cost):.2f}")
        llm = CircuitBreaker(client)
    if a.dry_run:  # a simulação é refeita do zero a cada vez
        (out / "runs.jsonl").unlink(missing_ok=True)
    try:
        run(a.conditions, a.syn_seeds, llm, out, resume=a.resume)
    except FileExistsError as exc:
        sys.exit(str(exc))
    if a.dry_run:
        price_in, price_out = PRICES[MODEL]
        est = estimate_cost(llm, price_in, price_out)
        by_cond: dict[str, int] = {}
        for c in llm.calls:
            cond = c["tag"].rsplit("/", 1)[-1]
            by_cond[cond] = by_cond.get(cond, 0) + 1
        print(f"\nSIMULAÇÃO DE CUSTO (nenhuma chamada à API) — {MODEL}, esforço {EFFORT}, "
              f"US$ {price_in}/{price_out} por MTok")
        for kind, k in sorted(est["by_kind"].items()):
            print(f"{kind:18} {k['calls']:>5} chamadas {k['input_tokens']:>12,.0f} tok. entrada "
                  f"{k['output_tokens']:>10,.0f} tok. saída  US$ {k['cost_usd']:.2f}")
        print(f"TOTAL US$ {est['cost_usd']:.2f}; chamadas por condição: {by_cond}")
        (out / "estimate.json").write_text(json.dumps({"estimate": est, "by_condition": by_cond}, indent=1))
    else:
        (out / "report.md").write_text(report(out))
        print("\nuso:", json.dumps(llm.usage(), ensure_ascii=False))
    print(f"saída em {out}")


def _load_env(path: Path) -> None:
    """Carrega ``CHAVE=valor`` de um .env sem sobrescrever o ambiente."""
    import os

    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY ausente (no ambiente ou em .env)")


if __name__ == "__main__":
    main()
