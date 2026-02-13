
import requests
from config import HF_API_KEY

MODEL_ID = "facebook/bart-large-mnli"
API_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json",
}

TOPICS = ["Sports", "Technology", "Business", "Politics", "Health"]


# ==============================
# HUGGING FACE REQUEST
# ==============================

def ask_hf(headline: str):
    payload = {
        "inputs": headline,
        "parameters": {"candidate_labels": TOPICS}
    }

    response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)

    if not response.ok:
        raise RuntimeError(f"HF error {response.status_code}: {response.text}")

    data = response.json()

    # If router wraps in list
    if isinstance(data, list):
        data = data[0]

    # If HF returns error
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(data["error"])

    # 🔥 CASE 1: Full ranking format
    if "labels" in data and "scores" in data:
        preds = [
            {"label": label, "score": score}
            for label, score in zip(data["labels"], data["scores"])
        ]
        return preds

    # 🔥 CASE 2: Only best prediction returned
    if "label" in data and "score" in data:
        return [data]  # wrap it in a list to match your system

    raise RuntimeError(f"Unexpected response format: {data}")


# ==============================
# HELPERS
# ==============================

def best_topic(preds: list):
    best = max(preds, key=lambda x: x["score"])
    return best["label"], best["score"]


def bar(score: float) -> str:
    pct = score * 100
    blocks = int(pct // 10)
    return "█" * blocks + "░" * (10 - blocks)


def show(headline: str, preds: list):
    top_label, top_score = best_topic(preds)

    print("\n" + "=" * 60)
    print("📰 News Topic Classifier")
    print("=" * 60)
    print("Headline:", headline)
    print(f"Best topic: {top_label}")
    print(f"Confidence: {round(top_score*100,1)}% [{bar(top_score)}]")

    print("\nTop 3 guesses:")
    top3 = sorted(preds, key=lambda x: x["score"], reverse=True)[:3]
    for i, p in enumerate(top3, start=1):
        print(f"{i}. {p['label']:<11} {round(p['score']*100,1)}% [{bar(p['score'])}]")

    print("=" * 60)


# ==============================
# MAIN
# ==============================

def main():
    print("Welcome! Type a news headline and I'll guess the topic.")
    print("Topics:", ", ".join(TOPICS))
    print("Type 'exit' to stop.\n")

    while True:
        headline = input("Headline: ").strip()

        if headline.lower() == "exit":
            print("Bye! Keep coding 🚀")
            break

        if not headline:
            print("Please type a headline (not empty).\n")
            continue

        try:
            preds = ask_hf(headline)
            show(headline, preds)

        except Exception as e:
            print("\n⚠️ Oops! Something went wrong.")
            print("Reason:", e)
            print("Tip: Check HF_API_KEY + internet.\n")


if __name__ == "__main__":
    main()
