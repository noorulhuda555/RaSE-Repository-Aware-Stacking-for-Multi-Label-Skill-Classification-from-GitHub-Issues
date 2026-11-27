# RaSE - NLBSE'27 Tool Competition (Skill Classification)

**RaSE** (*Repository-Aware Stacking for Skill Estimation*) is our submission for the **NLBSE'27 Tool Competition — Skill Classification**.

---

## 1. Task

The competition asks for a **multi-label classifier** that, for each GitHub issue, predicts the set of **API domains and sub-domains** (skills) needed to solve it.

| Item         | Detail                                                                                 |
| ------------ | -------------------------------------------------------------------------------------- |
| Dataset      | 7,245 merged pull requests from 11 popular Java repositories                           |
| Labels       | 217 hierarchical skill labels (domain / sub-domain)                                    |
| Source table | `nlbse_tool_competition_data_by_issue` in `skillscope_data.db`                     |
| Output       | One-hot multi-label vectors; ranking uses **metrics**, not raw vectors           |
| Eligibility  | Do **not** decrease precision, recall, or micro-F1 vs the leak-free RF baseline  |
| Ranking      | Largest positive Δmicro-F1 among eligible submissions (ties: precision, then runtime) |

**Leak-free competition baseline (eligibility floor):**

- Precision ≈ **0.7609**
- Recall ≈ **0.3249**
- Micro-F1 ≈ **0.4553** 

Leak-free results are obtained by running baseline: competition_baseline\main.py, results are saved to competition_baseline\results_variant_1.json in leak-free main.py, the prepocessing is done only on training data.

RaSE’s primary (leak-free) hold-out result:

- Precision **0.7826** · Recall **0.3906** · Micro-F1 **0.5211**
  (improves all three metrics vs the competition baseline)

---

## 2. Setup

### 2.1 Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2.2 Install requirements

```bash
pip install -r requirements.txt
```

Dependencies include: `numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `emoji`, `matplotlib`, `plotly`, and `nbformat`.

### 2.3 Run inference (organizers / reviewers)

1. Open `final_inference.ipynb`
2. Include dataset given by organizers, available at [dataset](https://huggingface.co/datasets/NLBSE/SkillCompetition)
3. **Run All**

The notebook auto-discovers the repo root, database (must be included in the folder) and shipped models. Outputs are written to `inference_outputs/`.

---

## 3. Tool description

RaSE is a modular multi-label skill classifier with a **leak-free** training protocol and a two-level stacking architecture.

**Pipeline**

1. **Preprocessing** — clean competition issues; fixed 80/20 hold-out (`seed=42`); train-only vocabularies and encoders
2. **Features** — identifier-aware BM25 text features; repository / author metadata; neighbor votes; temporal PR signals
3. **Level 1** — per-label signals (OvR logistic regression, k-NN, repo/author priors, temporal votes)
4. **Level 2** — meta-learning (per-label LR, pooled HistGradientBoosting, or blend; selected by OOF objective)
5. **Decision** — per-label thresholds with shrinkage + constrained calibration → one-hot skill vectors

**Two evaluation protocols**

| Protocol                           | Artifact               | Role                                                                                                                           |
| ---------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| **Leak-free (`original`)** | `rase_leak_free.pkl` | **Competition / eligibility** — honest hold-out                                                                         |
| **Leaky (`baseline`)**     | `rase_leaky.pkl`     | **Diagnostic only** — matches paper-style leaky setup (TF-IDF + duplicates + MLSMOTE before split); scores are inflated |

---

## 4. Repository guide — what each file is for

### Required to run inference

| Path                                   | Purpose                                                                           | How to use                                                                                                      |
| -------------------------------------- | --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `final_inference.ipynb`              | Main entry point for organizers                                                   | Open and **Run All**; evaluates both models, predicts skills side by side, exports metrics / one-hot CSVs |
| `main.py`                            | Training code + serialized class definitions (`OrigFeaturizer`, `Level1`, …) | Imported automatically by the inference notebook; also used to retrain                                          |
| `requirements.txt`                   | Python dependencies                                                               | `pip install -r requirements.txt`                                                                             |
| `data/skillscope_data.db`            | Competition SQLite dataset                                                        | Used by inference / training; no path edits needed                                                              |
| `model_artifacts/rase_leak_free.pkl` | Trained leak-free RaSE model                                                      | Loaded by `final_inference.ipynb` for eligibility metrics and predictions                                     |
| `model_artifacts/rase_leaky.pkl`     | Trained leaky diagnostic model                                                    | Loaded for paper-protocol comparison and dual skill prediction                                                  |

### Supporting / analysis

| Path                         | Purpose                                                   | How to use                                          |
| ---------------------------- | --------------------------------------------------------- | --------------------------------------------------- |
| `results_evaluation.ipynb` | Tables and plots comparing leak-free vs leaky runs        | Run after result JSONs exist                        |
| `results_nonleaky.json`    | Saved leak-free training metrics                          | Reference / plotting                                |
| `results_leaky.json`       | Saved leaky training metrics                              | Reference / plotting                                |
| `inference_outputs/`       | Predictions and metrics written by the inference notebook | Inspect CSVs / JSON after **Run All**         |
| `competition_baseline/`    | Organizer RF + TF-IDF baseline reference                  | Optional comparison with the official baseline code |
| `skillscope_eda.ipynb`     | Exploratory data analysis                                 | Optional                                            |
| `README.md`                | This guide                                                | —                                                  |

### Outputs produced by `final_inference.ipynb`

| File                                                            | Contents                                      |
| --------------------------------------------------------------- | --------------------------------------------- |
| `inference_outputs/rase_holdout_onehot_predictions.csv`       | Leak-free one-hot predictions on the hold-out |
| `inference_outputs/rase_holdout_metrics.json`                 | Leak-free metrics + eligibility               |
| `inference_outputs/rase_leaky_holdout_onehot_predictions.csv` | Leaky one-hot predictions (if enabled)        |
| `inference_outputs/rase_leaky_holdout_metrics.json`           | Leaky metrics vs paper baseline               |
| `inference_outputs/rase_both_protocols_metrics.json`          | Combined summary of both protocols            |

---

## 5. How to use

### A. Reproduce competition inference (recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then open `final_inference.ipynb` → **Run All.**

Toggle `RUN_LEAKY_HOLDOUT` in the first code cell only if you want to skip the slower leaky matrix rebuild. Dual single-issue prediction still works either way.

### B. Retrain (optional)

**Leak-free (competition):**

```bash
python main.py data/skillscope_data.db --save-model --model-dir model_artifacts --output results_nonleaky.json
```

Writes `model_artifacts/rase_leak_free.pkl`.

**Leaky (diagnostic):**

```bash
python main.py data/skillscope_data.db --protocol baseline --save-model --model-dir model_artifacts --output results_leaky.json
```

Writes `model_artifacts/rase_leaky.pkl`.

### C. Inspect prior result plots

Open `results_evaluation.ipynb` and run all cells to regenerate comparison tables and charts from the saved JSON results.

---

## 6. Conclusion

RaSE addresses NLBSE'27 skill classification with a reproducible, leak-free multi-label stacker that combines BM25 text features with repository, author, neighborhood, and temporal context. The shipped artifacts and `final_inference.ipynb` let organizers clone the repo, install `requirements.txt`, and evaluate both the **competition (leak-free)** and **diagnostic (leaky)** models without editing paths. Eligibility is determined solely by the leak-free protocol; RaSE improves precision, recall, and micro-F1 over the competition Random Forest baseline while remaining fully open and reproducible.
