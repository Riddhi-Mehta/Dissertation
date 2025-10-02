# Suicide Risk Classification — MSc Dissertation Code & Reproducibility

This repository contains the code, prompts, evaluation artifacts, and final saved transformer checkpoint for my MSc dissertation on classifying suicide risk from Reddit posts using (i) fine-tuned transformer baselines and (ii) GPT-4 prompting strategies (few-shot, chain-of-thought, hybrids).

**Ethics & Data Access**  
> The dataset used is restricted. You must obtain access and agree to the Data Usage Agreement (DUA) from the dataset owners before running anything that touches the data. See **Data & DUA** below.

---

## Repository structure

```
.
├─ Figures/                           # figures used in the dissertation
├─ GPT/
│  ├─ evaluation/                     # helper code for metrics/plots
│  ├─ examples.json                   # few-shot exemplars
│  ├─ gpt_centroid.py                 # vector-similarity/centroid variant
│  ├─ gpt.py                          # core GPT prompting runner
│  └─ prompts.json                    # prompt templates
├─ notebook/
│  └─ transformer.ipynb               # HF transformer training/eval notebook
├─ results/
│  ├─ gpt4_chain_of_thought.csv
│  ├─ gpt4_fewshot.csv
│  ├─ gpt4_fewshots_and_COT.csv       # few-shot + CoT (primary GPT run)
│  ├─ gpt4_refined_prompt.csv
│  ├─ gpt4_vector_fewshots_centroid.csv
│  ├─ huggingface_predictions.csv     # transformer predictions
│  └─ test_set_for_gpt.csv            # held-out test set formatted for GPT/transformers
├─ transformer-checkpoint/
│  └─ electra/                        # final saved HuggingFace Electra checkpoint
├─ requirements.txt
└─ README.md
```

---

## Quick start

### 1) Environment

- Python 3.10 recommended.
- Create and activate a virtual environment, then install deps:

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Configuration

Create a `.env` file in the project root. The scripts read your API key from an env var:

```ini
# .env
ELM_API_KEY=sk-...   # your OpenAI-compatible API key used in the scripts
# or set OPENAI_API_KEY if you prefer; keep it consistent with your code.
```

### 3) Data & DUA

- Obtain dataset access via the DUA from the original authors.
- Place your **test split** (formatted for Transformer runs) at `results/test_set_for_gpt.csv`.  
  Expected columns (header names must match):
  - `doc_id` — grouping identifier  
  - `title` — post titles concatenated by doc_id (string)  
  - `suicide risk label` — gold label (one of: `indicator`, `ideation`, `behavior`, `attempt`)  
  - `suicide factors` — optional concatenated factors (string; may be empty)

If your dataset file names differ, adjust paths in the scripts/notebook accordingly.

---

## Running experiments

### A) GPT-based prompting

All GPT runs read:
- prompt templates from `GPT/prompts.json`
- few-shot exemplars from `GPT/examples.json`

Outputs are CSVs in `results/` with at least:
- `doc_id`, `title` (or input text fields used),
- `true_label`, `predicted_label` (normalized to {indicator, ideation, behavior, attempt}),
- optional `rationale` / `cot` field for chain-of-thought variants (if stored),
- optional `confidence` or `score` columns (if the run produces them).

### B) Transformer baselines (HuggingFace)

Open the Jupyter notebook:

```
notebook/transformer.ipynb
```

The notebook covers:
- loading the dataset split,
- training/evaluating several transformers (e.g., DeBERTa/BERT/DistilBERT/RoBERTa/ELECTRA),
- imbalance handling (class weights / oversampling / focal loss),
- exporting predictions to `results/huggingface_predictions.csv`,
- basic plots (confusion matrices, per-class metrics).

The final fine-tuned Electra model is stored in:

```
transformer-checkpoint/electra/
```

This checkpoint can be re-loaded directly:

```python
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification

SAVED_DIR = "./transformer-checkpoint/electra"
config = AutoConfig.from_pretrained(SAVED_DIR)
tokenizer = AutoTokenizer.from_pretrained(SAVED_DIR)
model = AutoModelForSequenceClassification.from_pretrained(SAVED_DIR, config=config)
```

---

## Evaluation

Expected columns:
- `true_label` (gold)
- `predicted_label` (system output)

Common metrics:
- Overall Accuracy
- Macro-F1 / Weighted-F1
- Per-class Precision/Recall/F1
- Confusion Matrix

---

## Reproducibility notes

- **Randomness:** Transformers were run with fixed seeds where applicable; GPT outputs can vary across calls due to sampling and provider updates.  
- **Context sizes:** Transformer inputs were truncated to 512 tokens.  
- **Explainability:** SHAP/LIME were applied to the best transformer model (post-hoc feature attribution). GPT runs were **not** explained via SHAP/LIME.

---

## File glossary

- `transformer-checkpoint/electra/` — **final saved Electra model checkpoint** (used for evaluation + LIME/SHAP).  
- `GPT/prompts.json` — master prompt templates.  
- `GPT/examples.json` — labeled few-shot exemplars used for in-context learning.  
- `GPT/gpt.py` — main runner for few-shot / CoT / few-shot+CoT prompting.  
- `GPT/gpt_centroid.py` — retrieval-augmented variant using vector centroid similarity.  
- `results/test_set_for_gpt.csv` — held-out test set prepared for GPT runs.  
- `results/*.csv` — outputs of different strategies.  
- `results/huggingface_predictions.csv` — predictions from the best transformer.  
- `notebook/transformer.ipynb` — training & evaluation for transformer baselines.  
- `Figures/` — plots used in the dissertation (confusion matrices, SHAP/LIME, etc.).

---

## Data & DUA (from original authors)

Access to the **Suicide-Triggers-and-Risk Dataset** requires signing a DUA with the dataset owners. Key restrictions include (non-exhaustive):

- Do not reproduce or publish any part of users’ posts.
- Do not attempt to identify or contact any user in the dataset.
- Do not transfer the dataset to third parties.

For access requests or institutional wording concerns, contact the dataset owners as per their instructions. Always follow your institution’s ethics procedures.

---

## Citation

If you use this repository, please cite the original dataset paper and (if applicable) my dissertation:

- **Dataset:** “Suicide Risk Level Prediction and Suicide Trigger Detection: A Benchmark Dataset.”  
- **This work:** Suicide risk prediction in social media using LLMs and ML, University of Edinburgh, 2025.

(Replace with final BibTeX entries.)

---

## License

Code in this repository is provided for research/academic purposes. Dataset files are **not** included and remain under the original owners’ terms and DUA.
