"""Warnings and errors of a chat turn, in the user's language."""

from __future__ import annotations

from typing import Any, Optional

_MESSAGES = {
    "en": {
        "save_no_text_document": (
            "You asked to save a document, but no editable text document is attached "
            "(images can't be edited). Responding without saving."
        ),
        "save_several_documents": (
            "You asked to save a document, but several text documents are attached — "
            "attach exactly one to save. Responding without saving."
        ),
        "save_truncated": (
            "The answer hit the model's output limit before it was complete — "
            "nothing was saved to the workspace."
        ),
        "create_failed": "Couldn't create the file — the answer is shown in the chat instead.",
        "save_failed": "Couldn't save the document — the answer is shown in the chat instead.",
        "save_conflict": (
            "The document changed while the assistant was working — "
            "nothing was saved. Retry to apply changes to the latest version."
        ),
        "model_not_found": "Your chosen model {model} is no longer available. The default model is used instead.",
        "assistant_unavailable": "The assistant can't be reached right now. Please try again shortly.",
        "answer_failed": "The assistant couldn't finish the answer. Please try again.",
    },
    "de": {
        "save_no_text_document": (
            "Du möchtest ein Dokument speichern, aber es ist kein bearbeitbares Textdokument angehängt "
            "(Bilder lassen sich nicht bearbeiten). Die Antwort wird nicht gespeichert."
        ),
        "save_several_documents": (
            "Du möchtest ein Dokument speichern, aber es sind mehrere Textdokumente angehängt. "
            "Hänge genau eines an, um zu speichern. Die Antwort wird nicht gespeichert."
        ),
        "save_truncated": (
            "Die Antwort hat die maximale Länge des Modells erreicht und ist unvollständig. "
            "Im Workspace wurde nichts gespeichert."
        ),
        "create_failed": "Die Datei konnte nicht erstellt werden. Die Antwort steht stattdessen im Chat.",
        "save_failed": "Das Dokument konnte nicht gespeichert werden. Die Antwort steht stattdessen im Chat.",
        "save_conflict": (
            "Das Dokument wurde geändert, während der Assistent gearbeitet hat. Es wurde nichts gespeichert. "
            "Versuche es noch einmal, um die Änderungen auf die neueste Version anzuwenden."
        ),
        "model_not_found": "Dein gewähltes Modell {model} ist nicht mehr verfügbar. Stattdessen wird das Standardmodell verwendet.",
        "assistant_unavailable": "Der Assistent ist gerade nicht erreichbar. Bitte versuche es in Kürze noch einmal.",
        "answer_failed": "Der Assistent konnte die Antwort nicht fertigstellen. Bitte versuche es noch einmal.",
    },
}


def chat_message(key: str, language: Optional[str], **values: Any) -> str:
    """The text for ``key`` in the user's language (else English)."""
    messages = _MESSAGES.get((language or "").lower()[:2], _MESSAGES["en"])
    text = messages[key]
    for name, value in values.items():
        text = text.replace(f"{{{name}}}", str(value))
    return text
