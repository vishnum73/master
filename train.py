import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent


def normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


with open(BASE_DIR / "intents.json", encoding="utf-8") as file:
    data = json.load(file)

with open(BASE_DIR / "study_content.json", encoding="utf-8") as file:
    study_content = json.load(file)["topics"]

questions: list[str] = []
answers: list[str] = []

for item in data["data"]:
    questions.append(normalize(item["question"]))
    answers.append(item["answer"])

topic_templates = [
    "what is {alias}",
    "explain {alias}",
    "teach me {alias}",
    "i want to learn {alias}",
    "give overview of {alias}",
    "define {alias}",
]

for topic in study_content.values():
    topic_answer = f"{topic['explanation']} Example: {topic['example']}"
    for alias in topic["aliases"]:
        for template in topic_templates:
            questions.append(normalize(template.format(alias=alias)))
            answers.append(topic_answer)

vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
question_vectors = vectorizer.fit_transform(questions)

model = LogisticRegression(max_iter=2000)
model.fit(question_vectors, answers)

with open(BASE_DIR / "model.pkl", "wb") as file:
    pickle.dump(model, file)

with open(BASE_DIR / "vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print(f"Model trained successfully on {len(questions)} samples")
