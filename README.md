# STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation

[![arXiv](https://img.shields.io/badge/arXiv-2608.24237-b31b1b.svg)](https://arxiv.org/abs/2608.24237)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f5fa6.svg)](https://aaai.org/conference/aaai/aaai-27/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)

**AAAI 2027**

This repository contains the official implementation of **STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation**.

> Junyeong Maeng, Eunsong Kang, and Heung-Il Suk, “STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation,” *Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)*, Montréal, Canada, February 16–23, 2027.
> [[Paper]](https://arxiv.org/abs/2608.24237)

## Overall Framework

STRIVE generates a chest X-ray report for a current study given the patient's
prior study and report. Instead of handling every clinical decision inside one
model, it assigns diagnosis, attribute estimation, and temporal change reasoning
to three specialized **clinical decision agents**. The **Temporal Change Agent**
is further post-trained with **Progression-Aware GRPO**, a verifiable reward
that gives partial credit to direction-preserving errors. A deterministic
**Consistency Gate** reconciles the agent outputs into a **Structured Clinical
State (SCS)**, a frozen **Writer** generates the report from the SCS, and a
**Validation Agent** applies state-grounded edits to the final report.

<p align="center">
  <img src="assets/framework.png" alt="Overall framework of STRIVE" width="100%">
</p>

## Repository structure

```
STRIVE/
├── README.md               # this file
├── INSTALL.md              # environment, model resources, and service endpoints
├── LICENSE                 # MIT
├── CITATION.cff            # citation metadata for GitHub
├── assets/framework.png    # overall framework figure
├── docs/LCC.md             # guide to the LCC metric and its extractor
├── pyproject.toml          # package metadata and the four commands below
├── configs/
│   └── default.yaml        # model paths, endpoints, and resource files
├── src/strive/
│   ├── graph.py            # LangGraph pipeline of one inference run
│   ├── agents.py           # Diagnosis, Attribute, and Temporal Change Agents + Writer
│   ├── consistency.py      # Consistency Gate and Structured Clinical State
│   ├── retrieval.py        # IDF-weighted style retrieval
│   ├── validation.py       # Validation Agent (presence and change passes)
│   ├── prompts.py          # prompt templates of every agent
│   ├── backends.py         # local adapters and OpenAI-compatible endpoints
│   ├── schemas.py          # typed input and state contracts
│   ├── resources.py        # loaders for expert evidence, drafts, and corpus
│   ├── batch.py            # stage-major generation over a whole split
│   ├── cli.py              # `strive` and `strive-batch`
│   ├── training/
│   │   ├── sft.py          # supervised fine-tuning of the three agents
│   │   ├── grpo.py         # Progression-Aware GRPO for the Temporal Change Agent
│   │   ├── reward.py       # detection / coarse / fine reward
│   │   ├── data.py         # training records and prompt/target construction
│   │   └── cli.py          # `strive-train`
│   └── evaluation/
│       ├── lcc.py          # Longitudinal Change Concordance (LCC)
│       └── cli.py          # `strive-lcc`
└── tests/                  # unit and pipeline tests with mock backends
```

## Quick start

```bash
# 1. install
conda create -n strive python=3.11 -y && conda activate strive
pip install -e ".[local,train,test]"

# 2. place model directories under checkpoints/ and launch the services
#    (Writer/Validation LLM, LCC extractor, CheXbert labeler); see INSTALL.md

# 3. prepare the inference resources under data/ (see "Data resources" below)

# 4. generate the report of one study pair
strive --config configs/default.yaml \
       --input study_request.json \
       --output outputs/final_report.txt \
       --state outputs/clinical_state.json

# 5. generate a whole split
strive-batch --config configs/default.yaml \
             --input data/test_requests.jsonl \
             --output outputs/test_reports.jsonl
```

The package installs four commands.

| Command | Purpose |
| --- | --- |
| `strive` | Generate the report of one prior/current study pair |
| `strive-batch` | Generate the reports of a whole split |
| `strive-train` | Supervised fine-tuning and Progression-Aware GRPO |
| `strive-lcc` | Change-proposition extraction and LCC scoring |

`--state` is optional and writes the Structured Clinical State the report was
generated from, holding the diagnosis, attribute, change state, and image
probability of each of the 14 findings. `strive-batch` loads each adapted agent
once, applies it to every study, and releases it before the next one is loaded.
Passing `--resume` skips the studies already in the output file.

## Data resources

The default configuration expects three JSONL resources under `data/`.

- `expert_evidence.jsonl`: one record per study with the image path, view, and
  the scores of the seven frozen experts for all 14 CheXpert findings.
- `base_drafts.jsonl`: one PriorRG current-study draft per study
  (`study_id`, `report`).
- `retrieval_corpus.jsonl`: training reports and their positive findings
  (`report`, `positive_findings`).

An expert-evidence record has the following contract.

```json
{
  "study_id": "<study-id>",
  "image_path": "data/images/<image-file>",
  "view": "PA",
  "expert_evidence": {
    "<each of the 14 findings>": {
      "convnext": 0.0, "rad_dino": 0.0, "chexfound": 0.0,
      "medgemma": 0.0, "priorrg": 0.0, "chexagent": 0.0, "maira2": 0.0
    }
  },
  "report_stance": {
    "<each of the 12 disease findings>": "POS|NEG|UNC|UNM"
  }
}
```

The three classification experts give probabilities in `[0,1]`, and the four
generative experts give CheXbert reads of their reports in `{0, 0.5, 1}`.
`report_stance` is required for a prior study. A request identifies one
prior/current pair.

```json
{
  "current": {"study_id": "<current-study-id>"},
  "prior": {"study_id": "<prior-study-id>"},
  "prior_report": "<prior report text>",
  "time_gap_days": 7,
  "clinical_context": "<indication and history>",
  "views": "AP portable"
}
```

`current` and `prior` may instead carry `image_path`, `view`, `expert_evidence`,
and `report_stance` inline, and `base_draft` may be given inline as well. The
schemas in `src/strive/schemas.py` validate finding names, score ranges, and
required evidence before generation starts.

## Training

All three agents are trained with completion-only supervision on a frozen
backbone with a LoRA adapter. The validation split is scored every 50 steps,
and the best checkpoint is written to `--output-dir`.

```bash
# supervised fine-tuning (--agent diagnosis | attribute | temporal)
strive-train sft --agent diagnosis \
  --base-checkpoint checkpoints/Gemma-4-E4B-it \
  --train data/diagnosis_train.jsonl \
  --validation data/diagnosis_val.jsonl \
  --output-dir checkpoints/DiagnosisAgent

# Progression-Aware GRPO, initialized from the Temporal Change Agent SFT adapter
strive-train grpo \
  --base-checkpoint checkpoints/Gemma-4-E4B-it \
  --adapter-checkpoint checkpoints/TemporalChangeAgentSFT \
  --train data/temporal_train.jsonl \
  --validation data/temporal_val.jsonl \
  --output-dir checkpoints/TemporalChangeAgent
```

| Agent | Record fields |
| --- | --- |
| `diagnosis` | `study`, `states` (all 14 findings, `POS`/`UNC`/`NEG`) |
| `attribute` | `image_path`, `finding`, `characterization` (a modifier phrase or `none`) |
| `temporal` | `prior`, `current` (both with `report_stance`), `prior_report`, `current_report`, `time_gap_days`, `prior_diagnosis`, `current_diagnosis`, `changes` |

Both stages accept `--max-steps`, `--eval-steps`, `--learning-rate`,
`--batch-size`, `--gradient-accumulation-steps`, and `--seed`.
`strive-train grpo --help` lists the sampling options.

## Evaluation (LCC)

**LCC can be used on any longitudinal report generator without the STRIVE
models.** The full guide, including the extractor prompt, the matching rules,
a worked example, per-label F1, omission rate, and bootstrap intervals, is in
[`docs/LCC.md`](docs/LCC.md).

LCC converts each report into finding-level change propositions and scores them
deterministically. Reference and generated reports are extracted with the same
model, prompt, and decoding settings.

```bash
strive-lcc extract --input data/test_references.jsonl  --output outputs/reference_propositions.jsonl
strive-lcc extract --input outputs/test_reports.jsonl  --output outputs/prediction_propositions.jsonl
strive-lcc score --references  outputs/reference_propositions.jsonl \
                 --predictions outputs/prediction_propositions.jsonl
```

Scoring is reference-anchored. Each reference proposition is matched to an
unused candidate of the same finding, preferring an exact label and then an
agreeing direction, and an unmatched reference proposition counts as a miss. The
command reports macro-F1 at the coarse level (LCC-C, `new` merged into
`increased` and `resolved` into `decreased`) and at the fine level (LCC-F) over
the five change labels.

## Tests

The test suite runs on deterministic mock backends and needs no model or data.

```bash
pytest
```

## Citation

If you find this work useful, please cite our paper. Please also cite it when
using the Longitudinal Change Concordance (LCC) metric or its
change-proposition extractor in your research.

```bibtex
@misc{maeng2026strive,
  title         = {STRIVE: Multi-Agent Structured Temporal Reasoning with Integrated Verification for Longitudinal Radiology Report Generation},
  author        = {Maeng, Junyeong and Kang, Eunsong and Suk, Heung-Il},
  year          = {2026},
  eprint        = {2608.24237},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2608.24237}
}
```

## License

MIT. See `LICENSE`.
