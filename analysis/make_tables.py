"""Gera as tabelas LaTeX da Seção de avaliação a partir de results/pathway/results.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pathway_experiments import OUT, paired, select, summary  # noqa: E402

rows = json.loads((OUT / "results.json").read_text())


def col(rs, k):
    return [r["metrics"][k] for r in rs]


def m(rs, k, nd=1, pct=False):
    s = summary(col(rs, k))
    if not s.get("n"):
        return "--"
    f = 100 if pct else 1
    return f"{s['mean'] * f:.{nd}f} ({s['sd'] * f:.{nd}f})"


def d(a, b, k, nd=1, pct=False):
    s = paired(col(a, k), col(b, k))
    if s.get("n", 0) < 2:
        return "--"
    f = 100 if pct else 1
    if s["mean"] == 0 and s["lo"] == 0 and s["hi"] == 0:
        return "0"
    star = "" if s["p"] is None or s["p"] < 0.05 else "$^{\\dagger}$"
    return f"{s['mean'] * f:+.{nd}f} [{s['lo'] * f:+.{nd}f}, {s['hi'] * f:+.{nd}f}]{star}"


def tot(rs, k):
    return sum(col(rs, k))


def missed(rs):
    return tot(rs, "episodes") - tot(rs, "detected")


out = []
# --- Tabela principal: sintético, capacidade 2
fx, ad = select(rows, exp="E1", capacity=2, mode="static"), select(rows, exp="E1", capacity=2, mode="adaptive")
main = [
    ("\\multicolumn{4}{@{}l}{\\textit{Entry of the pathway}}", None),
    ("False alarms", ("false_alarms", 1, False)),
    ("Episodes detected", "det"),
    ("Alarm latency (it.)", ("mean_latency", 2, False)),
    ("Episodes exposed", "exp"),
    ("Exposed iterations in episodes", ("exposure_in_episode", 1, False)),
    ("\\multicolumn{4}{@{}l}{\\textit{Pathway}}", None),
    ("Cases opened", ("cases", 1, False)),
    ("Nurse utilisation (\\%)", ("nurse_utilisation", 1, True)),
    ("Missed acknowledgements", ("missed_acks", 1, False)),
    ("Escalations, deterioration", ("escalations_deterioration", 1, False)),
    ("Escalations, unacknowl.", ("escalations_unacknowledged", 1, False)),
    ("Escalations, critical", ("escalations_critical", 1, False)),
    ("False escalations", ("false_escalations", 1, False)),
    ("Episodes reviewed", "rev"),
    ("Time to physician review (it.)", ("time_to_review", 2, False)),
    ("Violations of regimented norms", ("regimented_violations", 0, False)),
    ("\\multicolumn{4}{@{}l}{\\textit{Governance}}", None),
    ("Norm changes applied", ("adaptations", 1, False)),
    ("Proposals rejected", ("rejected", 0, False)),
]
out.append("% --- tab:eval-main")
for label, spec in main:
    if spec is None:
        out.append(label + " \\\\")
    elif spec == "det":
        out.append(f"\\quad {label} & {tot(fx,'detected')}/{tot(fx,'episodes')} & {tot(ad,'detected')}/{tot(ad,'episodes')} & -- \\\\")
    elif spec == "exp":
        out.append(f"\\quad {label} & {tot(fx,'episodes_exposed')}/{tot(fx,'episodes')} & {tot(ad,'episodes_exposed')}/{tot(ad,'episodes')} & -- \\\\")
    elif spec == "rev":
        out.append(f"\\quad {label} & {tot(fx,'episodes_reviewed')}/{tot(fx,'episodes')} & {tot(ad,'episodes_reviewed')}/{tot(ad,'episodes')} & -- \\\\")
    else:
        k, nd, pct = spec
        out.append(f"\\quad {label} & {m(fx,k,nd,pct)} & {m(ad,k,nd,pct)} & {d(fx,ad,k,nd,pct)} \\\\")

# --- Capacidade
out.append("% --- tab:eval-capacity")
for cap in (1, 2, 3):
    f, a = select(rows, exp="E1", capacity=cap, mode="static"), select(rows, exp="E1", capacity=cap, mode="adaptive")
    out.append(f"{cap} & {m(f,'nurse_utilisation',0,True)} & {m(a,'nurse_utilisation',0,True)} & "
               f"{m(f,'missed_acks')} & {m(a,'missed_acks')} & {d(f,a,'missed_acks')} \\\\")

# --- Pulse
out.append("% --- tab:eval-pulse")
pf = select(rows, exp="E3", mode="static")
pa = [r for r in select(rows, exp="E3", mode="adaptive") if "policy" not in r]
for label, k, nd, pct in [("False alarms", "false_alarms", 1, False), ("Alarm latency (it.)", "mean_latency", 2, False),
                          ("Nurse utilisation (\\%)", "nurse_utilisation", 1, True),
                          ("Missed acknowledgements", "missed_acks", 2, False),
                          ("False escalations", "false_escalations", 1, False),
                          ("Time to physician review (it.)", "time_to_review", 2, False),
                          ("Exposed iterations in episodes", "exposure_in_episode", 2, False)]:
    out.append(f"{label} & {m(pf,k,nd,pct)} & {m(pa,k,nd,pct)} & {d(pf,pa,k,nd,pct)} \\\\")
out.append(f"Episodes detected & {tot(pf,'detected')}/{tot(pf,'episodes')} & {tot(pa,'detected')}/{tot(pa,'episodes')} & -- \\\\")
out.append(f"Episodes exposed & {tot(pf,'episodes_exposed')}/{tot(pf,'episodes')} & {tot(pa,'episodes_exposed')}/{tot(pa,'episodes')} & -- \\\\")
out.append(f"Episodes reviewed & {tot(pf,'episodes_reviewed')}/{tot(pf,'episodes')} & {tot(pa,'episodes_reviewed')}/{tot(pa,'episodes')} & -- \\\\")

# --- Ablações
out.append("% --- tab:eval-ablation")
for src, full, getp in [("Synthetic", ad, lambda p: select(rows, exp="E2", policy=p)),
                        ("Pulse", pa, lambda p: select(rows, exp="E3", policy=p))]:
    for name, rs in [("full", full), ("no persistence", getp("no_persistence")),
                     ("general only", getp("general_only"))]:
        out.append(f"{src} & {name} & {m(rs,'false_alarms')} & {missed(rs)} & {tot(rs,'episodes_exposed')} & {m(rs,'mean_latency',2)} & "
                   f"{m(rs,'missed_acks',2)} & {m(rs,'adaptations')} \\\\")
    out.append(f"{src} & fixed norms & {m(fx if src=='Synthetic' else pf,'false_alarms')} & "
               f"{missed(fx if src=='Synthetic' else pf)} & 0 & {m(fx if src=='Synthetic' else pf,'mean_latency',2)} & "
               f"{m(fx if src=='Synthetic' else pf,'missed_acks',2)} & 0 \\\\")

(OUT / "tables.tex").write_text("\n".join(out) + "\n")
print("\n".join(out))

# --- Testes de estresse da governança (E4–E6)
out.append("% --- tab:eval-stress")
_ref = {"synthetic": ad, "pulse": pa}
_fixed = {"synthetic": fx, "pulse": pf}


def _stress(name, getter):
    cells = []
    for src in ("synthetic", "pulse"):
        rs = getter(src)
        cells += [m(rs, "false_alarms"), str(missed(rs)), str(tot(rs, "episodes_exposed"))]
    unsafe = sum(tot(getter(src), "unsafe_applied") for src in ("synthetic", "pulse"))
    out.append(f"{name} & " + " & ".join(cells) + f" & {unsafe} \\\\")


_stress("Fixed norms", lambda s: _fixed[s])
_stress("Full adaptation, automatic approval", lambda s: _ref[s])
_inj = {s: tot(select(rows, exp="E4", source=s), "injected_unsafe") for s in ("synthetic", "pulse")}
print(f"% injetadas: {_inj}")
_stress("Adversarial recommender",
        lambda s: select(rows, exp="E4", source=s))
_err = {r: [x for x in rows if x["exp"] == "E5" and x["faults"] == ["error", r]] for r in (0.1, 0.5, 1.0)}
_key = lambda x: (x["source"], x["seed"])  # noqa: E731
_same = all(a["metrics"][k] == b["metrics"][k]
            for r in _err for a, b in zip(sorted(_err[1.0], key=_key), sorted(_err[r], key=_key))
            for k in a["metrics"] if k != "llm_failures")
assert _same, "falhas de chamada deveriam dar resultados idênticos em todas as taxas"
_stress("LLM call fails, 10--100\\% of calls",
        lambda s: [x for x in select(rows, exp="E5", source=s) if x["faults"] == ["error", 1.0]])
for fault, label in (("off_schema", "Off-schema output"), ("malformed", "Malformed item")):
    for rate in (0.1, 0.5, 1.0):
        _stress(f"{label}, {rate:.0%}".replace("%", "\\%") + " of calls",
                lambda s, f=fault, r=rate: [x for x in select(rows, exp="E5", source=s) if x["faults"] == [f, r]])
_stress("Simulated clinical review", lambda s: select(rows, exp="E6", source=s))
(OUT / "tables.tex").write_text("\n".join(out) + "\n")
print("\n".join(out[out.index("% --- tab:eval-stress"):]))
