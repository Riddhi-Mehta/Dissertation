import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Config
# -----------------------------
EMB_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
TEST_SIZE = 0.2
RANDOM_STATE = 42
OUT_CSV = "gpt4_vector_fewshots_centroid.csv"
OPENAI_MODEL = "gpt-4o"

# Self-consistency config
VOTES = 5
TEMP_HI = 0.5
BASE_TEMP = 0.4
TOP_P = 0.95

# -----------------------------
# Setup
# -----------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("ELM_API_KEY"))

# -----------------------------
# Load & group your data
# -----------------------------
df = pd.read_excel("../Post_level.xlsx")
df["doc_id"] = df["doc_id"].ffill()
df["suicide risk label"] = df["suicide risk label"].ffill()
df["suicide factors"] = df["suicide factors"].fillna("")

grouped_df = df.groupby("doc_id").agg({
    "title": lambda x: " ".join(str(s) for s in x if pd.notna(s)),
    "suicide risk label": "first",
    "suicide factors": lambda x: list(x.dropna())
}).reset_index()

grouped_df["text"] = grouped_df["suicide factors"].apply(lambda f: " ".join(set(f))) + " " + grouped_df["title"]
grouped_df.rename(columns={"suicide risk label": "label"}, inplace=True)
grouped_df["label"] = grouped_df["label"].str.strip().str.lower()

# -----------------------------
# Train/test split
# -----------------------------
train_df, test_df = train_test_split(
    grouped_df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=grouped_df["label"]
)
train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# -----------------------------
# Embeddings
# -----------------------------
embedder = SentenceTransformer(EMB_MODEL_NAME)
train_embeddings = embedder.encode(train_df["text"].tolist(), convert_to_numpy=True, show_progress_bar=True)
test_embeddings = embedder.encode(test_df["text"].tolist(), convert_to_numpy=True, show_progress_bar=True)

# -----------------------------
# Class centroids
# -----------------------------
labels = sorted(train_df["label"].unique())
label_to_indices = {lab: train_df[train_df["label"] == lab].index.values for lab in labels}
centroids = {
    lab: (train_embeddings[idxs].mean(axis=0) if len(idxs) > 0 else np.zeros(train_embeddings.shape[1], dtype=np.float32))
    for lab, idxs in label_to_indices.items()
}

# -----------------------------
# Retrieval: class-balanced + force attempt + force indicator
# -----------------------------
def get_class_balanced_examples(test_vec, m_per_class=1, force_attempt=True, force_indicator=True):
    sims = cosine_similarity(test_vec.reshape(1, -1), train_embeddings)[0]
    picks = []
    picked_ids = set()

    # Standard balanced retrieval
    for lab in labels:
        idxs = train_df[train_df["label"] == lab].index.values
        if len(idxs) == 0:
            continue
        sub = [(i, sims[i]) for i in idxs]
        top = sorted(sub, key=lambda x: (-x[1], np.random.rand()))[:m_per_class]
        for rank, (i, s) in enumerate(top, start=1):
            row = train_df.iloc[i]
            picks.append({
                "rank": rank, "doc_id": row["doc_id"], "title": row["title"],
                "factors": row["suicide factors"], "label": row["label"], "sim": float(s)
            })
            picked_ids.add(i)

    # Force at least one attempt example
    if force_attempt and not any(p["label"] == "attempt" for p in picks):
        idxs = train_df[train_df["label"] == "attempt"].index.values
        if len(idxs) > 0:
            best_idx = max(idxs, key=lambda i: sims[i])
            if best_idx not in picked_ids:
                row = train_df.iloc[best_idx]
                picks.append({
                    "rank": len(picks) + 1, "doc_id": row["doc_id"], "title": row["title"],
                    "factors": row["suicide factors"], "label": row["label"], "sim": float(sims[best_idx])
                })
                picked_ids.add(best_idx)

    # Force at least one indicator example
    if force_indicator and not any(p["label"] == "indicator" for p in picks):
        idxs = train_df[train_df["label"] == "indicator"].index.values
        if len(idxs) > 0:
            best_idx = max(idxs, key=lambda i: sims[i])
            if best_idx not in picked_ids:
                row = train_df.iloc[best_idx]
                picks.append({
                    "rank": len(picks) + 1, "doc_id": row["doc_id"], "title": row["title"],
                    "factors": row["suicide factors"], "label": row["label"], "sim": float(sims[best_idx])
                })
                picked_ids.add(best_idx)

    return sorted(picks, key=lambda x: -x["sim"])

# -----------------------------
# Centroid similarity helpers
# -----------------------------
def centroid_sims(test_vec):
    sims = {}
    for lab in labels:
        c = centroids[lab]
        sims[lab] = 0.0 if np.allclose(c, 0) else float(cosine_similarity(test_vec.reshape(1, -1), c.reshape(1, -1))[0, 0])
    return sims

def centroid_margin(c_sims):
    ranked = sorted(c_sims.items(), key=lambda x: -x[1])
    if len(ranked) < 2:
        return ranked[0][0], 0.0
    (w_lab, w_sim), (_, s_sim) = ranked[0], ranked[1]
    return w_lab, float(w_sim - s_sim)

# -----------------------------
# Prompt builder with centroid prior
# -----------------------------
def build_prompt(row, dynamic_examples, c_sims):
    c_sims_sorted = sorted(c_sims.items(), key=lambda x: -x[1])
    centroid_block = "\n".join([f"- {lab}: {sim:.3f}" for lab, sim in c_sims_sorted])

    prior_hint = ""
    if len(c_sims_sorted) >= 2:
        winner, second = c_sims_sorted[0], c_sims_sorted[1]
        margin = winner[1] - second[1]
        if margin >= 0.05:
            prior_hint = (
                f"\nHeuristic prior: This post is closest to the '{winner[0]}' centroid by a margin of {margin:.3f}. "
                f"Only override if the factors/title clearly contradict this.\n"
            )

    examples_block = "\n\n".join([
        f"""Example (rank {ex['rank']}, sim {ex['sim']:.3f}):
Factors: {", ".join(sorted(set(map(str, ex['factors']))))[:800] if isinstance(ex['factors'], (list, tuple)) else str(ex['factors'])}
Title: {ex['title']}
Known label: {ex['label']}"""
        for ex in dynamic_examples
    ])

    return f"""
You are a suicide risk detection expert.

Classify Reddit posts into one of the following suicide risk categories:

- indicator: signs of distress like depression, anxiety, trauma, or stress but no suicidal thoughts or plans.
- ideation: the user mentions suicidal thoughts or wishes to die but hasn't planned or acted on it.
- behavior: the user is showing suicidal behavior — planning, preparing, or self-harming, but not yet attempted.
- attempt: the user describes a suicide attempt or a crisis-level situation requiring immediate help.

You are given:
1) The current post's factors and title.
2) A small set of the most similar training examples with their known labels (retrieved via SBERT cosine similarity).
3) SBERT centroid similarities between the current post and each class prototype (higher = more semantically similar).

Use these as context, but rely on the definitions above to make the final call.

Bias warning: Do NOT infer higher-risk classes unless there is explicit evidence.
- Choose "indicator" when only distress is present without suicidal thoughts/plans/behaviors.
- Choose "attempt" ONLY if an actual attempt is described.
{prior_hint}
Centroid similarities (SBERT cosine) for this post:
{centroid_block}

Nearest labeled examples:
{examples_block}

Now classify this post:

Suicide Factors:
{row['suicide factors']}

Post Title:
{row['title']}

Explain your reasoning referencing the evidence (factors/title and any useful example patterns), and then conclude strictly with:
Final answer: [one of: indicator, ideation, behavior, attempt]
"""

# -----------------------------
# Parsing & post-processing
# -----------------------------
LABELS = ["indicator", "ideation", "behavior", "attempt"]
IDEATION_CUES = [
    "suicidal", "kill myself", "end it", "end my life", "die", "don't want to live",
    "take my life", "want to die", "suicide", "ending it", "not wake up"
]

def parse_final_label(text):
    lines = text.splitlines()
    for ln in reversed(lines):
        if "final answer:" in ln.lower():
            lab = ln.split(":", 1)[-1].strip().lower().replace(".", "").strip()
            if lab in LABELS:
                return lab
            if "indic" in lab: return "indicator"
            if "ideat" in lab: return "ideation"
            if "behav" in lab: return "behavior"
            if "att" in lab: return "attempt"
    return "UNKNOWN"

def postprocess_label(raw_label, c_sims, text_blob):
    winner, margin = centroid_margin(c_sims)
    has_ideation_cue = any(k in (text_blob or "").lower() for k in IDEATION_CUES)
    if raw_label == "ideation" and winner == "indicator" and margin >= 0.10 and not has_ideation_cue:
        return "indicator"
    return raw_label

# -----------------------------
# Inference loop
# -----------------------------
results = []
for i in tqdm(range(len(test_df)), total=len(test_df), desc="Classifying with GPT + vectors (+self-consistency)"):
    row = test_df.iloc[i]
    test_vec = test_embeddings[i]
    examples = get_class_balanced_examples(test_vec, m_per_class=1, force_attempt=True, force_indicator=True)
    c_sims = centroid_sims(test_vec)
    winner, margin = centroid_margin(c_sims)
    prompt = build_prompt(row, examples, c_sims)

    try:
        tallies = {lab: 0 for lab in LABELS}
        last_full = ""
        tokens_used = 0
        temperature = 0.2 if margin >= 0.08 else TEMP_HI

        for _ in range(VOTES):
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=TOP_P
            )
            full = resp.choices[0].message.content.strip()
            lab = parse_final_label(full)
            if lab in tallies:
                tallies[lab] += 1
            last_full = full
            tokens_used += getattr(resp, "usage", None).total_tokens if getattr(resp, "usage", None) else 0

        max_votes = max(tallies.values())
        tied = [lab for lab, cnt in tallies.items() if cnt == max_votes and cnt > 0]
        if len(tied) > 1:
            maj_label = max(tied, key=lambda lab: c_sims.get(lab, -1))
        else:
            maj_label = tied[0] if len(tied) == 1 else "UNKNOWN"

        text_blob = " ".join(map(str, row["suicide factors"])) + " " + str(row["title"])
        predicted_label = postprocess_label(maj_label, c_sims, text_blob)

    except Exception as e:
        last_full = str(e)
        predicted_label = "ERROR"
        tokens_used = 0
        print(f"Error on doc_id {row['doc_id']}: {e}")

    results.append({
        "doc_id": row["doc_id"],
        "true_label": row["label"],
        "predicted_label": predicted_label,
        "explanation": last_full,
        "tokens_used": tokens_used,
        "nearest_examples": str(examples),
        "centroid_sims": str(c_sims),
        "centroid_margin": margin,
    })

# -----------------------------
# Save
# -----------------------------
pd.DataFrame(results).to_csv(OUT_CSV, index=False)
print(f"Vector+GPT results saved to {OUT_CSV}")
