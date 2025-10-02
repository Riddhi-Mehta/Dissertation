from openai import OpenAI
import pandas as pd
import os
from dotenv import load_dotenv
from tqdm import tqdm
import json

load_dotenv()
client = OpenAI(api_key=os.getenv("ELM_API_KEY"))

# --------------------------
# Dataset loading + grouping
# --------------------------
df = pd.read_excel("../Post_level.xlsx")
df["doc_id"] = df["doc_id"].ffill()
df["suicide risk label"] = df["suicide risk label"].ffill()
df["suicide factors"] = df["suicide factors"].fillna("")

grouped_df = df.groupby("doc_id").agg({
    "title": lambda x: " ".join(str(s) for s in x if pd.notna(s)),
    "suicide risk label": "first",
    "suicide factors": lambda x: " ".join(list(x.dropna()))
}).reset_index()

# --------------------------------
# Helper to load few-shot examples
# --------------------------------
def load_examples(examples_file="examples.json"):
    with open(examples_file, "r", encoding="utf-8") as f:
        examples_data = json.load(f)

    formatted = []
    for ex in examples_data.values():
        block = (
            f"Factors: {ex['factors']}\n"
            f"Title: {ex['title']}\n"
            f"Explanation: {ex['explanation']}\n"
            f"Final answer: {ex['label']}"
        )
        formatted.append(block)
    return "\n\n".join(formatted)

# -----------------------------
# Helper to load and fill prompt
# -----------------------------
def load_prompt(prompt_key, row, prompts_file="prompts.json", examples_file="examples.json"):
    with open(prompts_file, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    if prompt_key not in prompts:
        raise ValueError(f"Prompt key '{prompt_key}' not found in {prompts_file}")

    prompt = prompts[prompt_key]

    # Fill placeholders from dataset row
    prompt = prompt.replace("{TITLE}", str(row.get("title", "")))
    prompt = prompt.replace("{FACTORS}", str(row.get("suicide factors", "")))
    prompt = prompt.replace("{LABEL}", str(row.get("suicide risk label", "")))

    # Insert examples if required
    if "{EXAMPLES}" in prompt:
        examples_text = load_examples(examples_file)
        prompt = prompt.replace("{EXAMPLES}", examples_text)

    return prompt

# ----------------------
# Run Few-shot + CoT GPT
# ----------------------
results = []
for _, row in tqdm(grouped_df.iterrows(), total=len(grouped_df)):
    prompt = load_prompt("fewshot_cot", row)   # 🔑 Use your prompts.json

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )
        full_response = response.choices[0].message.content.strip()

        # Extract prediction
        if "final answer:" in full_response.lower():
            prediction_line = [
                line for line in full_response.splitlines()
                if "final answer:" in line.lower()
            ][-1]
            predicted_label = prediction_line.split(":")[-1].strip().lower()
        else:
            predicted_label = "UNKNOWN"

        explanation = full_response
        tokens_used = response.usage.total_tokens

    except Exception as e:
        predicted_label = "ERROR"
        explanation = str(e)
        tokens_used = 0
        print(f"Error on doc_id {row['doc_id']}: {e}")

    results.append({
        "doc_id": row["doc_id"],
        "true_label": row["suicide risk label"],
        "predicted_label": predicted_label,
        "explanation": explanation,
        "tokens_used": tokens_used
    })

# ------------------------
# Save predictions to file
# ------------------------
pd.DataFrame(results).to_csv("results/gpt4_fewshots_and_COT-try.csv", index=False)
print("Few-shot + CoT results saved.")
