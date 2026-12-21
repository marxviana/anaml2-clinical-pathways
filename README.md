# anaml2-clinical-pathways

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25503190.svg)](https://doi.org/10.5281/zenodo.25503190)

Code and data for the article

> M. Viana, E. Cirilo, P. Alencar, D. Cowan, C. Lucena.
> **Governed LLM-Assisted Adaptation of Clinical Alarm Pathways: The ANA-ML 2.0 Modelling Language and Framework.**
> Submitted to *Discover Artificial Intelligence* (Springer Nature), 2026.

The repository contains the executable framework (`llm-mas`), the intensive-care model with the
complete alarm pathway (acknowledgement, assessment and escalation), the scripts of the evaluation
(Section 8 of the article), the eight Pulse Physiology Engine trajectories it uses, and the results
of all 690 runs. Every run reported in the article is deterministic and makes no call to an LLM.

## Contents

| Path | What it is |
|---|---|
| `src/llm_mas/norms/` | ANA-ML 2.0 constructs: `Norm`, `SafetyBound`, context norms, versioned `NormKnowledgeBase` with `NormChange` records, LLM-based recommender, validator and auditor with their deterministic counterparts, adaptation engine and human supervisor |
| `src/llm_mas/scenarios/icu.py` | Intensive-care model: alarm norms, safety bounds, regimented critical alarm, deterministic recommender, `threshold_exposure` (risk exposure created by adapted thresholds) |
| `src/llm_mas/scenarios/icu_pathway.py` | Alarm pathway: obligations ACK, ASSESS, ESC-DET and RESPOND of designated clinicians, regimented escalations ESC-UNACK and ESC-CRIT, nurse, physician and escalation agents (Section 5) |
| `src/llm_mas/scenarios/pulse_icu.py` | Patients driven by pre-generated Pulse Physiology Engine trajectories |
| `analysis/pathway_experiments.py` | Experiments E1–E6 of Section 8 |
| `analysis/make_tables.py` | LaTeX rows of the evaluation tables |
| `analysis/pathway_llm.py` | Runner for the same pathway with an LLM recommender and/or validator, with cost simulation, cost cap and resume. **Not used in the article**; kept for follow-up work |
| `data/pulse/pulse_seed[0-7].json` | The eight Pulse trajectories (Pulse 4.3.1, generated offline) |
| `results/pathway/` | `results.json` (all 690 runs), `report.md` (paired statistics), `tables.tex` |
| `tests/` | 99 tests, including the episode of Table 3, the stress tests and the exposure metric |

## Experiments (Section 8)

* **E1** synthetic source, 30 seeds, fixed vs adaptive norms, nurse capacity 1, 2 and 3;
* **E2** ablations: without persistence, general norms only;
* **E3** Pulse physiology, 8 trajectories, with the same comparison and ablations;
* **E4** adversarial recommender: seven unsafe proposals at every review;
* **E5** failing model output: a simulated LLM that fails in 10%, 50% or 100% of the calls
  (error, off-schema answer, malformed item);
* **E6** simulated clinical review in place of automatic approval.

## Reproducing the results

Python 3.10 or later.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,analysis]"
.venv/bin/python -m pytest -q                       # 99 tests
.venv/bin/python analysis/pathway_experiments.py    # 690 runs, about one minute on 8 cores
.venv/bin/python analysis/make_tables.py
```

`pathway_experiments.py` rewrites `results/pathway/`; with the same code the files are identical
to the versioned ones.

## LLM runs (optional, paid)

The framework can run the recommender and the validator with Claude through the Anthropic API
(`pip install -e ".[llm]"`, key in `.env`, see `.env.example`). `analysis/pathway_llm.py --dry-run`
estimates the cost without calling the API. No result of the article depends on these runs.

## Related repositories

Each article of this line of work has its own repository (DOIs cover all versions):

| Repository | Article | DOI |
|---|---|---|
| [mas-anaml-llm](https://github.com/marxviana/mas-anaml-llm) | Workshop paper *Trustworthy LLM Agent Autonomy Through Normative Governance: Norm Deviation versus Norm Adaptation* (IEEE BigData 2026 workshop) | — |
| [mas-llm-studies](https://github.com/marxviana/mas-llm-studies) | *Do Large Language Models Improve Adaptive Normative Agents?* (submitted to IEEE Access) | [10.5281/zenodo.25492697](https://doi.org/10.5281/zenodo.25492697) |
| **anaml2-clinical-pathways** (this repository) | *Governed LLM-Assisted Adaptation of Clinical Alarm Pathways: The ANA-ML 2.0 Modelling Language and Framework* (submitted to Discover Artificial Intelligence) | [10.5281/zenodo.25503190](https://doi.org/10.5281/zenodo.25503190) |
| [anaml3-metamodel](https://github.com/marxviana/anaml3-metamodel) | *ANA-ML 3.0: An Evidence-Driven Metamodel for Adaptive Normative Multi-Agent Systems with Large Language Models, Institutions and Open Populations* (in preparation) | [10.5281/zenodo.25501360](https://doi.org/10.5281/zenodo.25501360) |

## License and citation

Source code (`src/`, `analysis/`, `tests/`) is released under the [MIT License](LICENSE). The Pulse trajectories (`data/`) and the results (`results/`) are released under [CC BY 4.0](LICENSE-DATA). The repository is archived on Zenodo: DOI [10.5281/zenodo.25503190](https://doi.org/10.5281/zenodo.25503190) (all versions; version 1.0.0, submitted with the article, is [10.5281/zenodo.25503191](https://doi.org/10.5281/zenodo.25503191)). To cite it, use the metadata in [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).
