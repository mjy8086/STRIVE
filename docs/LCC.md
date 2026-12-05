# Longitudinal Change Concordance (LCC)

LCC measures whether a generated chest X-ray report preserves the
finding-specific temporal changes stated in the reference report. General
report-level metrics can stay high when a report states the right findings but
the wrong change, so LCC scores each reference-stated change separately and
distinguishes a missed change, a direction-preserving error (e.g. `increased`
for `new`), and a direction reversal (e.g. `decreased` for `increased`).

LCC has two steps.

1. **Extraction.** An instruction-tuned LLM converts every report into a list of
   finding-level *change propositions*, each a finding and one of five change
   labels.
2. **Scoring.** A deterministic scorer matches the propositions of each
   generated report to those of its reference and computes macro-F1 at a coarse
   level (LCC-C) and a fine level (LCC-F).

The reference and generated reports must be extracted with the same model,
prompt, and decoding settings.

## 1. Using LCC on your own reports

LCC does not need any STRIVE model. The core installation is enough.

```bash
pip install -e .
```

**Step 1. Serve the extractor.** We use Gemma-4-31B behind an OpenAI-compatible
endpoint. With vLLM:

```bash
vllm serve <path-to-Gemma-4-31B> --served-model-name Gemma-4-31B --port 8010
export STRIVE_LCC_BASE_URL=http://127.0.0.1:8010/v1
export STRIVE_LCC_API_KEY=local
```

The extractor settings are read from the `evaluation.lcc_extractor` section of
`configs/default.yaml`.

```yaml
evaluation:
  lcc_extractor:
    model: Gemma-4-31B                 # served model name
    base_url_environment: STRIVE_LCC_BASE_URL
    api_key_environment: STRIVE_LCC_API_KEY
    max_new_tokens: 1024               # initial output budget
    max_new_tokens_limit: 4096         # budget ceiling
```

**Step 2. Prepare the reports.** Write one JSONL file for the references and one
per system, with one study per line. The `study_id` values must match across the
files.

```json
{"study_id": "s50414267", "report": "Compared to the prior study, the left pleural effusion has increased. ..."}
```

**Step 3. Extract and score.**

```bash
strive-lcc extract --input data/test_references.jsonl --output outputs/reference_propositions.jsonl
strive-lcc extract --input outputs/test_reports.jsonl  --output outputs/prediction_propositions.jsonl
strive-lcc score --references  outputs/reference_propositions.jsonl \
                 --predictions outputs/prediction_propositions.jsonl \
                 --output outputs/lcc.json
```

`score` prints (or writes) the number of studies, the number of scored reference
propositions, LCC-C and LCC-F, the F1 of every label, and the omission rate.
Adding `--bootstrap 2000` also reports 95% bootstrap intervals, and
`--baseline <propositions of another system>` adds the paired difference to that
system (Section 4). The output below is the result of STRIVE against MedRAX on
the Longitudinal-MIMIC test split reported in the paper.

```bash
strive-lcc score --references  outputs/reference_propositions.jsonl \
                 --predictions outputs/strive_propositions.jsonl \
                 --baseline    outputs/medrax_propositions.jsonl \
                 --bootstrap 2000 --seed 0
```

```json
{
  "studies": 2058,
  "reference_propositions": 3275,
  "LCC-C": 0.394,
  "LCC-F": 0.2829,
  "fine_per_label": {"new": 0.1954, "increased": 0.3159, "decreased": 0.2,
                     "resolved": 0.1926, "stable": 0.5105},
  "coarse_per_label": {"increased": 0.4068, "decreased": 0.2647, "stable": 0.5105},
  "omission_rate": 0.4605,
  "bootstrap": {
    "resamples": 2000,
    "seed": 0,
    "LCC-C": {"estimate": 0.394, "ci95": [0.3726, 0.4166]},
    "LCC-F": {"estimate": 0.2829, "ci95": [0.2553, 0.3092]},
    "delta LCC-C": {"estimate": 0.2012, "ci95": [0.1742, 0.2288]},
    "delta LCC-F": {"estimate": 0.1549, "ci95": [0.1255, 0.1829]}
  }
}
```

Every study in the reference file is scored. A study missing from the
prediction file is treated as a report with no propositions, so all of its
reference changes count as misses.

## 2. Extractor

### Findings and labels

The extractor may use 13 CheXpert findings (all 14 except No Finding):

Atelectasis, Cardiomegaly, Enlarged Cardiomediastinum, Consolidation, Edema, Lung Lesion, Lung Opacity, Pleural Effusion, Pleural Other, Pneumonia, Pneumothorax, Fracture, Support Devices.

Support Devices may be extracted but is excluded from scoring, so LCC is scored
over the 12 disease findings. Each proposition carries one of five change
labels.

| Label | Meaning |
| --- | --- |
| `new` | newly present, interval development |
| `increased` | worsened, progressed, larger, more extensive |
| `decreased` | improved, smaller, less extensive, resolving, partial clearing |
| `resolved` | absent now after previously present, no longer seen, cleared |
| `stable` | unchanged, stable, similar, persistent, redemonstrated, no significant change |

Only explicitly stated changes are extracted. A finding without a stated change
produces no proposition, so the label set has no `none`.

### Comparison pre-filter

A report that contains none of the comparison cues below cannot state a change,
so it is assigned an empty list without calling the LLM. The check is a
case-insensitive substring match.

`compared`, `comparison`, `prior`, `previous`, `interval`, `since`, `earlier`, `again`, `redemonstrat`, `change`, `stable`, `persist`, `new`, `increase`, `decrease`, `worsen`, `improve`, `progress`, `resolv`, `cleared`, `no longer`, `similar`, `developed`, `residual`, `recurrent`

### Prompt

The extractor is called once per report with the following system message.

```text
You extract longitudinal change propositions from chest radiology reports.

Return compact JSON only: a list of objects. Each object must have exactly these keys:
- finding: one of the allowed findings
- label: one of new, increased, decreased, resolved, stable
- evidence_span: the exact sentence or clause supporting the proposition
- change_cue: the exact temporal/change phrase
- mention: the finding phrase
- laterality: left, right, bilateral, or empty string
- region: upper, mid, lower, hilar, mediastinal, or empty string

Rules:
- Extract only explicit comparison/progression statements.
- Do not infer change from current findings alone.
- stable includes unchanged, stable, similar, persistent, redemonstrated, no new, no significant change.
- new means newly present/interval development.
- increased means worsened/progressed/larger/more extensive.
- decreased means improved/smaller/less extensive/resolving/partial clearing.
- resolved means absent now after previously present/no longer seen/cleared.
- Ignore non-clinical dates and comparison boilerplate unless a finding change is stated.
- If no explicit finding-level change exists, return [].
- Do not include explanations, markdown, confidence, or extra keys.
```

The user message lists the allowed findings and labels and then the report.

```text
Allowed findings: Atelectasis, Cardiomegaly, Enlarged Cardiomediastinum, Consolidation, Edema, Lung Lesion, Lung Opacity, Pleural Effusion, Pleural Other, Pneumonia, Pneumothorax, Fracture, Support Devices
Allowed labels: new, increased, decreased, resolved, stable

Report:
<report text>

JSON:
```

### Decoding and parsing

- Decoding is greedy (`temperature=0`).
- Generation starts with a budget of 1,024 tokens. When the response stops
  because of the length limit, the budget is doubled and the report is
  extracted again, up to 4,096 tokens, so a long report is not read as a short
  list.
- The JSON array in the response is parsed. A proposition whose finding is not
  an allowed finding is dropped, and a label outside the five labels raises an
  error.

Each line of the output file holds the propositions of one study.

```json
{"study_id": "s50414267", "propositions": [
  {"finding": "Pleural Effusion", "label": "increased",
   "evidence_span": "the left pleural effusion has increased",
   "change_cue": "increased", "mention": "pleural effusion",
   "laterality": "left", "region": ""}
]}
```

Only `finding` and `label` are used for scoring. The other fields record the
supporting text for inspection.

## 3. Scoring

### Matching

Matching is reference-anchored and done per study. For every reference
proposition, in order:

1. Collect the unused generated propositions with the **same finding**.
2. If none exists, the reference proposition is **unmatched** and receives the
   prediction `none`.
3. Otherwise choose, in this order of preference, a candidate with the **same
   fine label**, then one with the **same coarse direction**, then any remaining
   candidate of that finding.
4. The chosen candidate is consumed and cannot be matched again.

Each reference proposition therefore yields one (reference label, predicted
label) pair, where the predicted label can be `none`.

### LCC-F and LCC-C

- **LCC-F** is the macro-F1 over the five fine labels (`new`, `increased`,
  `decreased`, `resolved`, `stable`).
- **LCC-C** first maps both labels to a clinical direction (`new` and
  `increased` to *increased*, `resolved` and `decreased` to *decreased*,
  `stable` unchanged) and takes the macro-F1 over these three directions.

For each label, a pair counts as a true positive when both labels equal it, a
false positive when only the predicted label equals it, and a false negative
when only the reference label equals it. An unmatched reference change is thus
a false negative of its label. The per-label F1 values are averaged over the
full label set, so rare directional changes weigh as much as the dominant
`stable` label.

### Worked example

| Study | Reference | Generated | Fine pair | Coarse pair |
| --- | --- | --- | --- | --- |
| s1 | Pleural Effusion `increased` | Pleural Effusion `increased` | increased / increased | increased / increased |
| s1 | Edema `new` | Edema `increased` | new / increased | increased / increased |
| s1 | Cardiomegaly `stable` | (no Cardiomegaly proposition) | stable / none | stable / none |
| s2 | Pneumothorax `resolved` | Pneumothorax `decreased` | resolved / decreased | decreased / decreased |

- **LCC-F.** `increased` has one true positive and one false positive (F1 2/3),
  and `new`, `decreased`, `resolved`, and `stable` each have F1 0, giving
  (2/3)/5 = **0.133**.
- **LCC-C.** *increased* and *decreased* are both correct (F1 1), and *stable*
  is missed (F1 0), giving 2/3 = **0.667**.
- **Omission rate.** One of the four reference changes (Cardiomegaly) has no
  candidate, giving **0.25**.

The direction-preserving errors (`new` read as `increased`, `resolved` read as
`decreased`) lower LCC-F but not LCC-C.

## 4. Additional analyses

Besides LCC-C and LCC-F, `score` reports three analyses that are computed from
the same aligned pairs.

**Per-label F1.** `fine_per_label` gives the F1 of each of the five change
labels, and `coarse_per_label` the F1 of each direction (`increased` for
worsening, `decreased` for improving, and `stable`). LCC-F and LCC-C are the
means of these two groups. Because `stable` dominates the reference changes
(2,219 of 3,275 on the Longitudinal-MIMIC test split, against 175 `new`, 410
`increased`, 384 `decreased`, and 87 `resolved`), the per-label scores show
whether a system also recovers the rarer directional changes.

**Omission rate.** The fraction of reference changes that have no candidate
proposition of the same finding, i.e. changes stated in the reference that the
generated report does not address at all.

**Bootstrap intervals.** With `--bootstrap B`, the studies are resampled with
replacement `B` times and LCC is recomputed on every resample, since it is a
corpus-level macro-F1 rather than a mean of study-level scores. The 2.5th and
97.5th percentiles give the 95% interval. The study identifiers are sorted and
resampled with Python's `random.Random(seed)`, so a fixed `--seed` reproduces
the same intervals. With `--baseline`, the second system is scored on the same
resamples, and the intervals of the paired differences (`delta LCC-C`,
`delta LCC-F`, this system minus the baseline) are reported as well. The
numbers in the STRIVE paper use `B = 2000` and seed `0`.

## 5. Python API

The extractor and scorer can also be called directly.

```python
from strive.backends import OpenAICompatibleBackend
from strive.evaluation import ChangePropositionExtractor, bootstrap_lcc, compute_lcc

backend = OpenAICompatibleBackend.from_environment(
    model="Gemma-4-31B",
    base_url_variable="STRIVE_LCC_BASE_URL",
    api_key_variable="STRIVE_LCC_API_KEY",
)
extractor = ChangePropositionExtractor(backend)

references = {sid: extractor.extract(text) for sid, text in reference_reports.items()}
predictions = {sid: extractor.extract(text) for sid, text in generated_reports.items()}

score = compute_lcc(references, predictions)
print(score.coarse, score.fine)   # LCC-C, LCC-F
print(score.fine_per_label, score.coarse_per_label, score.omission_rate)

intervals = bootstrap_lcc(references, predictions, resamples=2000, seed=0)
print(intervals["LCC-C"].lower, intervals["LCC-C"].upper)
```

Any object with a `complete(system_prompt, user_prompt, max_new_tokens)` method
returning `(text, finish_reason)` can replace the backend.

## 6. Reporting recommendations

- Extract the reference and every compared system with the same extractor,
  prompt, and decoding settings, and report the extractor model.
- Report both LCC-C and LCC-F. LCC-C rewards the correct clinical direction,
  and LCC-F additionally requires the exact change state.
- When comparing systems, report bootstrap intervals with a fixed seed, and use
  `--baseline` for the paired difference.
- Extract the references once and reuse the same reference file for every
  system.

## 7. Citation

If you use LCC or its change-proposition extractor in your research, please cite:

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
