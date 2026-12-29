"""The prompt names the language of the question only when the message leaves no doubt."""

import pytest

from universal_agentic_framework.orchestration.helpers.question_language import (
    answer_language,
    in_another_language,
    question_language,
)


@pytest.mark.parametrize("message", [
    "What is the capital of Peru?",
    "And how many people live there?",
    "Thanks! Can you explain this in more detail?",
    "What does „Feierabend“ mean?",
    "Which region sold the most in umsatz_2026.csv?",
    "Revenue by month",
    "I live in Los Angeles, what should I see there?",
])
def test_english(message):
    assert question_language(message) == "English"


@pytest.mark.parametrize("message", [
    "Was ist die Hauptstadt von Peru?",
    "Und wie viele Menschen leben dort?",
    "Umsatz pro Monat",
    "Was heißt \"to give up\"?",
    "Welcher Kunde hat in sales_by_region.csv am meisten gekauft?",
    "Was macht mein Meeting mit dem Marketing Team?",
])
def test_german(message):
    assert question_language(message) == "German"


@pytest.mark.parametrize("message", [
    "",
    "ok",
    "42",
    "Berlin",
    "https://example.com/what-is-this",
    "Quelle est la capitale du Pérou ?",
    "Wat is de hoofdstad van Peru?",
    "¿Cuál es la capital de Perú?",
    "Qual è la capitale del Perù?",
    "Fasse das zusammen: The company has grown in all of its regions and will hire more people this year.",
    "Translate this: Der Umsatz ist in allen Regionen gewachsen und wir werden mehr Leute einstellen.",
])
def test_unclear_or_another_language(message):
    assert question_language(message) is None


@pytest.mark.parametrize("message,language", [
    ("Please answer in German.", "German"),
    ("Kannst du bitte auf Englisch antworten?", "English"),
    ("Antworte mir auf Französisch: Was ist ein Atom?", "French"),
])
def test_a_wish_in_the_message_wins(message, language):
    assert answer_language(message, ["Antworte immer auf Spanisch"], []) == (language, True)


@pytest.mark.parametrize("message", [
    "Warum antwortest du auf Englisch?",
    "Du sollst nicht auf Englisch antworten!",
    "Wie antworte ich ihm auf Englisch?",
    "Schreibe eine E-Mail auf Englisch an meinen Chef",
])
def test_complaints_and_tasks_are_no_wish(message):
    assert answer_language(message, [], []) == ("German", False)


def test_earlier_wishes():
    question = "Und wie viele Menschen leben dort?"
    assert answer_language(question, ["Antworte ab jetzt immer auf Englisch.", "Was ist ein Atom?"], []) == ("English", True)
    assert answer_language(question, ["Always answer in English", "Antworte ab jetzt auf Deutsch"], []) == ("German", True)
    assert answer_language(question, ["Answer in English: was ist ein Atom?"], []) == (None, False)
    assert answer_language(question, ["What is an atom?"], []) == ("German", False)
    assert answer_language(question, [], ["User lives in Graz.", "User wants all answers to be in English."]) == ("English", True)


def test_in_another_language():
    german = "Die Hauptstadt von Peru ist Lima."
    assert in_another_language("English", ["What is the capital of Peru?", german])
    assert not in_another_language("German", ["Berlin", german])
    assert not in_another_language("English", [[{"type": "image_url"}], "42"])
