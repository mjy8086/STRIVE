# Installation guide

This document collects the steps needed to run the inference and training
pipelines of STRIVE.

## 1. Python environment

```bash
conda create -n strive python=3.11 -y
conda activate strive
pip install -e ".[local,train,test]"
```

Python 3.10 or newer is required. The core installation contains the
LangGraph pipeline and the endpoint clients. The `local` extra adds the packages
that load the three locally adapted clinical decision agents, and `train` adds
the packages used by the two training stages.

## 2. Model resources

Place the model directories below the project root. The paths are set in
`configs/default.yaml`.

```text
checkpoints/
  Gemma-4-E4B-it/          # backbone of the Diagnosis and Temporal Change Agents
  MedGemma-1.5-4B-it/      # backbone of the Attribute Agent
  DiagnosisAgent/          # LoRA adapter trained with strive-train sft
  AttributeAgent/          # LoRA adapter trained with strive-train sft
  TemporalChangeAgent/     # LoRA adapter trained with strive-train grpo
```

The adapters are trained with `strive-train` (see `README.md`). The frozen
models below are used as released and are not trained by STRIVE.

| Component | Role |
| --- | --- |
| ConvNeXt, RAD-DINO, CheXFound | Classification experts that give per-finding probabilities |
| MedGemma, PriorRG, CheXagent, MAIRA-2 | Generative experts whose reports are read by CheXbert |
| PriorRG | Base draft of the current study (`data/base_drafts.jsonl`) |
| Qwen3.6-27B | Writer and Validation Agent |
| Gemma-4-31B | Change-proposition extractor of LCC |
| CheXbert | Labeler of the generative experts and the Validation Agent |

The expert scores and base drafts are computed once and stored in the JSONL
resources described in `README.md`, so the experts are not run during
inference.

## 3. Service endpoints

The Writer and Validation Agent share one OpenAI-compatible endpoint, and the LCC
extractor uses a second one. Any OpenAI-compatible server works. With vLLM:

```bash
vllm serve <path-to-Qwen3.6-27B> --served-model-name Qwen3.6-27B --port 8000
vllm serve <path-to-Gemma-4-31B> --served-model-name Gemma-4-31B --port 8010
```

Thinking mode of the Writer model is disabled through `extra_body` in
`configs/default.yaml`. Point STRIVE to the services with environment variables.

```bash
export STRIVE_LLM_BASE_URL=http://127.0.0.1:8000/v1
export STRIVE_LLM_API_KEY=local
export STRIVE_LCC_BASE_URL=http://127.0.0.1:8010/v1
export STRIVE_LCC_API_KEY=local
export STRIVE_CHEXBERT_URL=http://127.0.0.1:8011
```

## 4. CheXbert labeling service

The Validation Agent reaches CheXbert through a small HTTP service. It takes a
list of reports and returns one label vector per report. The 14 entries follow
the CheXpert finding order of `src/strive/constants.py`, and `1` marks a present
finding.

```text
POST {STRIVE_CHEXBERT_URL}/label
  {"reports": ["<report text>"]}
  -> {"labels": [[0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0]]}
```

## 5. Dataset

STRIVE is evaluated on Longitudinal-MIMIC, the longitudinal subset of
MIMIC-CXR, with its official train, validation, and test splits. MIMIC-CXR is
available on PhysioNet under its credentialed data use agreement, and no study
data, reports, or derived outputs are distributed with this repository.

## 6. Tests

```bash
pytest
```

The tests use deterministic mock backends and require no model, service, or
study data.
