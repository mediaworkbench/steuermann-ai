"""What the user reads when the model gave no answer."""

from __future__ import annotations

_MESSAGES = {
    "en": {
        "context_window_exceeded": "The request is too long for this model. Please shorten your message or start a new conversation.",
        "rate_limit": "The model is temporarily unavailable due to rate limits. Please try again in a moment.",
        "auth_error": "There is a configuration error with the AI provider. Please contact the administrator.",
        "service_unavailable": "The AI model is currently unavailable. Please try again shortly.",
        "error": "LLM Error: {detail}",
    },
    "de": {
        "context_window_exceeded": "Die Anfrage ist zu lang für dieses Modell. Bitte kürze deine Nachricht oder beginne einen neuen Chat.",
        "rate_limit": "Das Modell ist gerade ausgelastet. Bitte versuche es gleich noch einmal.",
        "auth_error": "Die Verbindung zum KI-Anbieter ist falsch eingerichtet. Bitte wende dich an den Administrator.",
        "service_unavailable": "Das KI-Modell ist gerade nicht erreichbar. Bitte versuche es in Kürze noch einmal.",
        "error": "Fehler beim KI-Modell: {detail}",
    },
}


def llm_failure_message(error_type: str, detail: str, lang: str) -> str:
    """Message for ``_classify_error``'s ``error_type`` in the user's language (else English)."""
    messages = _MESSAGES.get((lang or "").lower()[:2], _MESSAGES["en"])
    return messages.get(error_type, messages["error"]).replace("{detail}", detail[:100])
