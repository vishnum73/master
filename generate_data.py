import json
import random

greeting_pairs = [
    ("hi", "Hello! How can I help you today?"),
    ("hello", "Hi there! Ask me something about technology."),
    ("hey", "Hey! What would you like to know?"),
    ("good morning", "Good morning! How can I help you?"),
    ("good evening", "Good evening! What can I do for you?"),
    ("good afternoon", "Good afternoon! Ask me anything about technology."),
    ("hello there", "Hello there! How can I assist you?"),
    ("hi chatbot", "Hi! I am ready to answer your questions."),
    ("hey bot", "Hey! Let's talk about technology."),
    ("greetings", "Greetings! What would you like to learn today?"),
]

topic_answers = {
    "artificial intelligence": "Artificial intelligence is the simulation of human intelligence by machines.",
    "machine learning": "Machine learning is a branch of AI where systems learn patterns from data.",
    "deep learning": "Deep learning is a type of machine learning that uses neural networks with many layers.",
    "data science": "Data science combines statistics, programming, and domain knowledge to extract insights from data.",
    "web development": "Web development is the process of building and maintaining websites and web applications.",
    "cyber security": "Cyber security protects systems, networks, and data from digital attacks.",
    "cloud computing": "Cloud computing delivers computing services such as storage and servers over the internet.",
    "blockchain": "Blockchain is a distributed digital ledger used to record transactions securely.",
    "internet of things": "The Internet of Things connects physical devices so they can collect and exchange data.",
    "robotics": "Robotics is the field of designing and building machines that can perform tasks automatically.",
}

question_templates = [
    "tell me about {topic}",
    "what is {topic}",
    "can you explain {topic}",
    "give me information about {topic}",
    "i want to learn about {topic}",
]

records = []

for question, answer in greeting_pairs:
    records.append({"question": question, "answer": answer})

for topic, answer in topic_answers.items():
    for template in question_templates:
        records.append({"question": template.format(topic=topic), "answer": answer})

    records.append(
        {
            "question": f"define {topic}",
            "answer": answer,
        }
    )

for _ in range(300):
    topic = random.choice(list(topic_answers.keys()))
    template = random.choice(question_templates)
    records.append({"question": template.format(topic=topic), "answer": topic_answers[topic]})

data = {"data": records}

with open("intents.json", "w", encoding="utf-8") as file:
    json.dump(data, file, indent=4)

print(f"{len(records)} training samples generated")
