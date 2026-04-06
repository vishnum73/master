from __future__ import annotations

import json
import pickle
import random
import re
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

app = FastAPI(title="Study Chatbot")
BASE_DIR = Path(__file__).resolve().parent


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class ResetRequest(BaseModel):
    session_id: str | None = None


with open(BASE_DIR / "model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open(BASE_DIR / "vectorizer.pkl", "rb") as vectorizer_file:
    vectorizer = pickle.load(vectorizer_file)

with open(BASE_DIR / "intents.json", encoding="utf-8") as data_file:
    dataset = json.load(data_file)

with open(BASE_DIR / "study_content.json", encoding="utf-8") as study_file:
    study_content = json.load(study_file)

study_topics = study_content["topics"]

exact_answers = {
    item["question"].strip().lower(): item["answer"]
    for item in dataset["data"]
}

sessions: dict[str, dict[str, object]] = {}

FALLBACK_RESPONSE = (
    "I can help with explanations, revision, quiz, and practice for Arrays, Stack, "
    "Binary Tree, DBMS, Operating System, Computer Networks, and Machine Learning. "
    "Try messages like 'explain stack', 'quiz on dbms', or 'give array problems'."
)

DEFAULT_SUGGESTIONS = [
    "Explain stack",
    "Practice arrays",
    "Quiz on DBMS",
    "Revise machine learning",
]

GREETING_INPUTS = {
    "hi",
    "hello",
    "hey",
    "hii",
    "hiii",
    "helo",
    "good morning",
    "good afternoon",
    "good evening",
}

GREETING_RESPONSES = [
    "Hello! I am here and ready to help. You can ask me doubts, study topics, quiz questions, or even ask for a study plan.",
    "Hi! What would you like to work on today: concepts, revision, practice questions, or a study schedule?",
    "Hey! I can chat normally and also help with education topics like DSA, DBMS, AI, exam prep, and study planning.",
]

HOW_ARE_YOU_INPUTS = {
    "how are you",
    "how are you doing",
    "how r you",
    "how are u",
    "are you fine",
}

HOW_ARE_YOU_RESPONSES = [
    "I am doing well and ready to help you study. Tell me what you want to learn today.",
    "I am good, thanks for asking. We can work on subject doubts, revision, practice, or a study plan.",
]

THANKS_INPUTS = {
    "thanks",
    "thank you",
    "thanks a lot",
    "thx",
    "ty",
}

THANKS_RESPONSES = [
    "You are welcome. If you want, I can continue with more explanation, practice questions, or a short revision.",
    "Happy to help. Send the next topic whenever you are ready.",
]

BYE_INPUTS = {
    "bye",
    "goodbye",
    "see you",
    "ok bye",
    "see you later",
}

BYE_RESPONSES = [
    "Bye. Keep going, and come back anytime you want to study or revise.",
    "See you soon. I will be here whenever you need help with learning or exam preparation.",
]

IDENTITY_INPUTS = {
    "who are you",
    "what are you",
    "introduce yourself",
}

STUDY_PLAN_KEYWORDS = (
    "study plan",
    "study plane",
    "study schedule",
    "study timetable",
    "time table",
    "roadmap",
    "how should i study",
    "how to study",
    "plan for exam",
    "preparation plan",
)

EXAM_HELP_KEYWORDS = (
    "exam prep",
    "exam preparation",
    "prepare for exam",
    "how to prepare",
    "exam tomorrow",
    "exam next week",
    "revision strategy",
    "how to revise",
)

STUDY_SKILL_KEYWORDS = (
    "cant focus",
    "can t focus",
    "how to focus",
    "concentration",
    "procrastination",
    "motivate me",
    "study tips",
    "how can i study better",
)

EDUCATION_GUIDANCE_KEYWORDS = (
    "assignment",
    "homework",
    "project idea",
    "project",
    "syllabus",
    "career",
    "course",
    "education",
)

FOLLOW_UP_HINTS = {
    "example",
    "give example",
    "one more",
    "continue",
    "next",
    "practice",
    "quiz",
    "revision",
    "revise",
    "summary",
    "explain more",
}

MODE_KEYWORDS = {
    "quiz": ("quiz", "mcq", "test me", "ask questions", "mock test"),
    "practice": ("practice", "problem", "problems", "leetcode", "exercise", "questions"),
    "revision": ("revise", "revision", "summary", "quick recap", "notes"),
    "example": ("example", "sample", "use case"),
    "explain": ("explain", "what is", "define", "teach", "understand"),
}

OPTION_LABELS = ("A", "B", "C", "D")

alias_map: list[tuple[str, str]] = []
for topic_key, topic in study_topics.items():
    aliases = set(topic["aliases"])
    aliases.add(topic["label"].lower())
    for alias in aliases:
        alias_map.append((alias.lower(), topic_key))

alias_map.sort(key=lambda item: len(item[0]), reverse=True)


def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9+#\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def get_session(session_id: str | None) -> tuple[str, dict[str, object]]:
    session_key = session_id or "default"
    if session_key not in sessions:
        sessions[session_key] = {
            "last_topic": None,
            "last_mode": "chat",
            "quiz": None,
        }
    return session_key, sessions[session_key]


def choose_reply(options: list[str]) -> str:
    return random.choice(options)


def contains_any(message: str, phrases: tuple[str, ...] | set[str]) -> bool:
    return any(phrase in message for phrase in phrases)


def build_response(
    message: str,
    *,
    session_id: str,
    topic: str | None = None,
    mode: str = "chat",
    suggestions: list[str] | None = None,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "response": message,
        "session_id": session_id,
        "topic": topic,
        "mode": mode,
        "suggestions": suggestions or DEFAULT_SUGGESTIONS,
    }
    if extra:
        payload["meta"] = extra
    return payload


def detect_topic(message: str, session: dict[str, object]) -> str | None:
    for alias, topic_key in alias_map:
        if alias in message:
            return topic_key

    active_quiz = session.get("quiz")
    if isinstance(active_quiz, dict):
        return str(active_quiz.get("topic"))

    last_topic = session.get("last_topic")
    if isinstance(last_topic, str):
        if message in FOLLOW_UP_HINTS:
            return last_topic
        if any(keyword in message for keyword in ("it", "that", "this topic", "same topic")):
            return last_topic
        if any(keyword in message for keywords in MODE_KEYWORDS.values() for keyword in keywords):
            return last_topic

    return None


def detect_mode(message: str, session: dict[str, object]) -> str:
    if session.get("quiz"):
        resolved = resolve_quiz_answer(message, session)
        if resolved:
            return "quiz_answer"
        if message in {"skip", "next"}:
            return "quiz_answer"

    for mode, keywords in MODE_KEYWORDS.items():
        if any(keyword in message for keyword in keywords):
            return mode

    return "chat"


def format_topic_label(topic_key: str) -> str:
    return str(study_topics[topic_key]["label"])


def get_topic_suggestions(topic_key: str) -> list[str]:
    label = format_topic_label(topic_key)
    return [
        f"Explain {label}",
        f"Practice {label}",
        f"Quiz on {label}",
        f"Revise {label}",
    ]


def get_study_support_suggestions(topic_key: str | None = None) -> list[str]:
    if topic_key:
        label = format_topic_label(topic_key)
        return [
            f"Make a study plan for {label}",
            f"Revise {label}",
            f"Practice {label}",
            f"Quiz on {label}",
        ]

    return [
        "Make a study plan",
        "How to prepare for exams",
        "Give study tips",
        "Explain DSA",
    ]


def build_explanation(topic_key: str) -> str:
    topic = study_topics[topic_key]
    return (
        f"{topic['label']}\n\n"
        f"{topic['explanation']}\n\n"
        f"Example: {topic['example']}"
    )


def build_revision(topic_key: str) -> str:
    topic = study_topics[topic_key]
    bullets = "\n".join(f"- {point}" for point in topic["revision_points"])
    return f"Quick revision for {topic['label']}:\n{bullets}"


def build_practice(topic_key: str) -> str:
    topic = study_topics[topic_key]
    sections: list[str] = [f"Practice set for {topic['label']}:"]

    for difficulty in ("easy", "medium", "hard"):
        sections.append(f"\n{difficulty.title()}:")
        for item in topic["practice"][difficulty]:
            sections.append(
                f"- {item['title']}: {item['focus']}. Hint: {item['hint']}"
            )

    return "\n".join(sections)


def extract_timeframe(message: str) -> str | None:
    match = re.search(r"(\d+)\s*(days|day|weeks|week|months|month)", message)
    if not match:
        return None
    count = match.group(1)
    unit = match.group(2)
    return f"{count} {unit}"


def build_study_plan(message: str, topic_key: str | None) -> str:
    timeframe = extract_timeframe(message)
    subject = format_topic_label(topic_key) if topic_key else "your subjects"
    intro = f"Sure, here is a simple study plan for {subject}"
    if timeframe:
        intro += f" over {timeframe}"
    intro += ":\n"

    plan_lines = [
        "1. Start by listing the exact chapters or problem types you need to finish.",
        "2. Study in 45 to 50 minute blocks, then take a 10 minute break.",
        "3. Spend one session understanding concepts and the next session solving questions.",
        "4. Revise short notes or formulas at the end of the day for 15 to 20 minutes.",
        "5. Keep one daily practice test, quiz, or previous-year-question session to check progress.",
    ]

    if topic_key:
        plan_lines.append(
            f"6. Focus extra on the core patterns of {format_topic_label(topic_key)} and review mistakes after each practice set."
        )
    else:
        plan_lines.append(
            "6. Divide your time into concept study, problem solving, and revision so you improve steadily instead of only reading."
        )

    closing = (
        "\nIf you want, I can also make a custom plan based on your subject, exam date, and how many hours you can study each day."
    )
    return intro + "\n".join(plan_lines) + closing


def build_exam_guidance(topic_key: str | None) -> str:
    subject = format_topic_label(topic_key) if topic_key else "your exam"
    return (
        f"Here is a practical way to prepare for {subject}:\n"
        "1. Finish the important syllabus first instead of trying to do everything randomly.\n"
        "2. Study concepts briefly, then move quickly to problems, MCQs, or previous-year questions.\n"
        "3. Make one-page revision notes for definitions, formulas, and common mistakes.\n"
        "4. Revise weak areas again within 24 hours so you do not forget them.\n"
        "5. In the final round, solve timed questions and focus on accuracy, not just speed.\n\n"
        "If you tell me the subject, I can turn this into a more specific exam strategy."
    )


def build_study_skills_reply() -> str:
    return (
        "A simple way to study better is:\n"
        "1. Pick one clear goal for each session instead of studying everything at once.\n"
        "2. Use short focused sessions of about 45 minutes.\n"
        "3. Practice recall by closing your notes and explaining the topic in your own words.\n"
        "4. Solve questions right after learning the concept.\n"
        "5. Keep your phone away during study time and review mistakes at the end.\n\n"
        "If you want, I can help with focus tips, revision strategy, or a daily timetable."
    )


def build_education_guidance_reply(message: str) -> str:
    if "assignment" in message or "homework" in message:
        return (
            "For assignments or homework, a good approach is to first understand the question clearly, break it into small tasks, solve the easy part first, and then review the final answer for mistakes. "
            "If you paste the question or tell me the subject, I can help step by step."
        )

    if "project" in message:
        return (
            "For education projects, choose something small, useful, and easy to explain. Good options are a quiz app, study planner, attendance tracker, notes summarizer, or chatbot for subject doubts. "
            "I can also suggest project ideas based on your branch like CSE, AI, or data science."
        )

    if "career" in message or "course" in message:
        return (
            "I can help with course and career guidance too. A simple path is to build strong basics, practice regularly, make small projects, and revise interview topics. "
            "Tell me your branch or goal, such as placement, higher studies, web development, AI, or data science, and I will suggest a roadmap."
        )

    return (
        "I can help with many education-related chats: study plans, subject explanations, exam preparation, assignments, projects, revision, and practice questions. "
        "Tell me your goal and I will guide you in a simple way."
    )


def maybe_handle_conversation(message: str, session: dict[str, object]) -> dict[str, object] | None:
    topic_key = detect_topic(message, session)

    if message in GREETING_INPUTS:
        return {
            "text": choose_reply(GREETING_RESPONSES),
            "mode": "chat",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if message in HOW_ARE_YOU_INPUTS:
        return {
            "text": choose_reply(HOW_ARE_YOU_RESPONSES),
            "mode": "chat",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if message in THANKS_INPUTS:
        return {
            "text": choose_reply(THANKS_RESPONSES),
            "mode": "chat",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if message in BYE_INPUTS:
        return {
            "text": choose_reply(BYE_RESPONSES),
            "mode": "chat",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if message in IDENTITY_INPUTS:
        return {
            "text": (
                "I am your study chatbot. I can reply like a normal assistant for casual messages and also help with explanations, quizzes, practice questions, study plans, exam preparation, assignments, and other education-related chats."
            ),
            "mode": "chat",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if contains_any(message, STUDY_PLAN_KEYWORDS):
        if topic_key:
            session["last_topic"] = topic_key
        session["last_mode"] = "study_plan"
        return {
            "text": build_study_plan(message, topic_key),
            "mode": "study_plan",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if contains_any(message, EXAM_HELP_KEYWORDS):
        if topic_key:
            session["last_topic"] = topic_key
        session["last_mode"] = "exam_help"
        return {
            "text": build_exam_guidance(topic_key),
            "mode": "exam_help",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if contains_any(message, STUDY_SKILL_KEYWORDS):
        session["last_mode"] = "study_skills"
        return {
            "text": build_study_skills_reply(),
            "mode": "study_skills",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    if contains_any(message, EDUCATION_GUIDANCE_KEYWORDS):
        session["last_mode"] = "education_guidance"
        return {
            "text": build_education_guidance_reply(message),
            "mode": "education_guidance",
            "topic": topic_key,
            "suggestions": get_study_support_suggestions(topic_key),
        }

    return None


def start_quiz(topic_key: str, session: dict[str, object]) -> dict[str, object]:
    session["quiz"] = {
        "topic": topic_key,
        "index": 0,
        "score": 0,
    }
    session["last_topic"] = topic_key
    session["last_mode"] = "quiz"
    return build_quiz_prompt(topic_key, 0)


def build_quiz_prompt(topic_key: str, index: int) -> dict[str, object]:
    topic = study_topics[topic_key]
    question = topic["quiz"][index]
    option_lines = [
        f"{label}. {option}"
        for label, option in zip(OPTION_LABELS, question["options"])
    ]
    text = (
        f"Quiz on {topic['label']} - Question {index + 1}/{len(topic['quiz'])}\n\n"
        f"{question['question']}\n"
        + "\n".join(option_lines)
        + "\n\nReply with A, B, C, or D. You can also type 'skip'."
    )
    return {
        "text": text,
        "meta": {
            "quiz_active": True,
            "question_number": index + 1,
            "total_questions": len(topic["quiz"]),
        },
    }


def resolve_quiz_answer(message: str, session: dict[str, object]) -> str | None:
    quiz_state = session.get("quiz")
    if not isinstance(quiz_state, dict):
        return None

    topic_key = str(quiz_state["topic"])
    question = study_topics[topic_key]["quiz"][int(quiz_state["index"])]
    cleaned = message.strip().upper()

    if cleaned in OPTION_LABELS:
        return cleaned

    normalized = normalize_text(message)
    for label, option in zip(OPTION_LABELS, question["options"]):
        if normalize_text(option) == normalized:
            return label

    return None


def evaluate_quiz_answer(message: str, session: dict[str, object]) -> dict[str, object]:
    quiz_state = session.get("quiz")
    if not isinstance(quiz_state, dict):
        return {
            "text": "There is no active quiz right now. Say 'quiz on stack' or another topic to begin.",
            "mode": "quiz",
            "topic": None,
            "meta": {"quiz_active": False},
        }

    topic_key = str(quiz_state["topic"])
    question_index = int(quiz_state["index"])
    question = study_topics[topic_key]["quiz"][question_index]

    if message in {"skip", "next"}:
        chosen = None
        is_correct = False
    else:
        chosen = resolve_quiz_answer(message, session)
        if not chosen:
            return {
                "text": "Please answer with A, B, C, or D. You can also type the full option text or 'skip'.",
                "mode": "quiz",
                "topic": topic_key,
                "meta": {"quiz_active": True},
            }
        is_correct = chosen == question["answer"]

    if is_correct:
        quiz_state["score"] = int(quiz_state["score"]) + 1

    next_index = question_index + 1
    total_questions = len(study_topics[topic_key]["quiz"])

    answer_label = question["answer"]
    answer_text = question["options"][OPTION_LABELS.index(answer_label)]
    feedback = (
        "Correct." if is_correct else f"Not quite. The correct answer is {answer_label}. {answer_text}."
    )

    details = f"{feedback} {question['explanation']}"

    if next_index >= total_questions:
        score = int(quiz_state["score"])
        session["quiz"] = None
        session["last_mode"] = "quiz"
        return {
            "text": (
                f"{details}\n\nQuiz finished for {format_topic_label(topic_key)}. "
                f"Your score: {score}/{total_questions}.\n"
                "You can ask for revision, more practice, or start another quiz."
            ),
            "mode": "quiz",
            "topic": topic_key,
            "meta": {
                "quiz_active": False,
                "score": score,
                "total_questions": total_questions,
            },
        }

    quiz_state["index"] = next_index
    next_prompt = build_quiz_prompt(topic_key, next_index)
    return {
        "text": f"{details}\n\n{next_prompt['text']}",
        "mode": "quiz",
        "topic": topic_key,
        "meta": next_prompt["meta"],
    }


def handle_topic_mode(
    message: str,
    topic_key: str,
    mode: str,
    session: dict[str, object],
) -> dict[str, object]:
    session["last_topic"] = topic_key
    session["last_mode"] = mode

    if mode == "practice":
        return {
            "text": build_practice(topic_key),
            "mode": "practice",
            "topic": topic_key,
            "meta": {"quiz_active": False},
        }

    if mode == "revision":
        return {
            "text": build_revision(topic_key),
            "mode": "revision",
            "topic": topic_key,
            "meta": {"quiz_active": False},
        }

    if mode == "example":
        topic = study_topics[topic_key]
        return {
            "text": (
                f"Example for {topic['label']}:\n"
                f"{topic['example']}\n\n"
                "If you want, I can also explain the concept step by step or give practice questions."
            ),
            "mode": "example",
            "topic": topic_key,
            "meta": {"quiz_active": False},
        }

    if mode == "quiz":
        quiz_payload = start_quiz(topic_key, session)
        return {
            "text": quiz_payload["text"],
            "mode": "quiz",
            "topic": topic_key,
            "meta": quiz_payload["meta"],
        }

    return {
        "text": build_explanation(topic_key),
        "mode": "explain",
        "topic": topic_key,
        "meta": {"quiz_active": False},
    }


def maybe_answer_from_model(message: str) -> str | None:
    exact_match = exact_answers.get(message)
    if exact_match:
        return exact_match

    message_vector = vectorizer.transform([message])
    if getattr(message_vector, "nnz", 0) == 0:
        return None

    probabilities = model.predict_proba(message_vector)
    confidence = float(probabilities.max())
    if confidence < 0.35:
        return None

    return str(model.predict(message_vector)[0])


def help_message() -> str:
    return (
        "Study assistant modes:\n"
        "- Explain a topic: 'explain binary tree'\n"
        "- Practice problems: 'give array problems'\n"
        "- Revision notes: 'revise os'\n"
        "- Quiz mode: 'quiz on dbms'\n\n"
        "I also remember the last topic in the current chat, so after 'explain stack' you can say 'give example' or 'start quiz'."
    )


def process_chat(message: str, session_id: str | None = None) -> dict[str, object]:
    cleaned_message = normalize_text(message)
    session_key, session = get_session(session_id)

    if not cleaned_message:
        return build_response(
            "Please type a message first.",
            session_id=session_key,
            mode="chat",
        )

    if cleaned_message in {"help", "features", "what can you do", "menu"}:
        return build_response(
            help_message(),
            session_id=session_key,
            mode="help",
            suggestions=DEFAULT_SUGGESTIONS,
        )

    conversation_reply = maybe_handle_conversation(cleaned_message, session)
    if conversation_reply:
        return build_response(
            conversation_reply["text"],
            session_id=session_key,
            topic=conversation_reply.get("topic"),
            mode=str(conversation_reply["mode"]),
            suggestions=list(conversation_reply["suggestions"]),
        )

    mode = detect_mode(cleaned_message, session)
    topic_key = detect_topic(cleaned_message, session)

    if mode == "quiz_answer":
        quiz_result = evaluate_quiz_answer(cleaned_message, session)
        return build_response(
            quiz_result["text"],
            session_id=session_key,
            topic=quiz_result.get("topic"),
            mode=str(quiz_result["mode"]),
            suggestions=get_topic_suggestions(str(quiz_result["topic"])) if quiz_result.get("topic") else DEFAULT_SUGGESTIONS,
            extra=dict(quiz_result.get("meta", {})),
        )

    if topic_key:
        topic_result = handle_topic_mode(cleaned_message, topic_key, mode, session)
        return build_response(
            topic_result["text"],
            session_id=session_key,
            topic=topic_key,
            mode=str(topic_result["mode"]),
            suggestions=get_topic_suggestions(topic_key),
            extra=dict(topic_result.get("meta", {})),
        )

    model_reply = maybe_answer_from_model(cleaned_message)
    if model_reply:
        session["last_mode"] = "chat"
        return build_response(
            model_reply,
            session_id=session_key,
            mode="chat",
            suggestions=DEFAULT_SUGGESTIONS,
        )

    return build_response(
        FALLBACK_RESPONSE,
        session_id=session_key,
        mode="chat",
        suggestions=DEFAULT_SUGGESTIONS,
    )


@app.get("/")
def home() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/topics")
def get_topics() -> dict[str, object]:
    return {
        "topics": [
            {
                "key": topic_key,
                "label": topic["label"],
            }
            for topic_key, topic in study_topics.items()
        ]
    }


@app.get("/chat")
def chat_get(msg: str, session_id: str | None = None) -> dict[str, object]:
    return process_chat(msg, session_id)


@app.post("/chat")
def chat_post(request: ChatRequest) -> dict[str, object]:
    return process_chat(request.message, request.session_id)


@app.post("/reset-session")
def reset_session(request: ResetRequest) -> dict[str, object]:
    session_key, session = get_session(request.session_id)
    session["last_topic"] = None
    session["last_mode"] = "chat"
    session["quiz"] = None
    return {
        "ok": True,
        "session_id": session_key,
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
