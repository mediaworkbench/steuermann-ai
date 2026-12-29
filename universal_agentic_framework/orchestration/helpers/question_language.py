"""The language of a chat message, by its common words.

Small models keep answering in the language of the earlier messages, even when told to follow
the latest one, but do follow "answer in English". So the prompt names the language, and only
when the message leaves no doubt.
"""

import re
from typing import Any, List, Optional

_WORDS = {
    "English": frozenset(
        "the a and or but of to for from with without about is are was were be been do does did has have had "
        "can could would should what which who whom whose when where why how this that these those there it its "
        "i you he she we they my your his her our their me him them not no yes please thanks thank hello many "
        "much more most least than if then give show tell write explain translate summarize list make find "
        "compare use using by let's what's who's how's it's i'm don't".split()
    ) - {"was", "his", "her", "list", "a"},  # German words too, or used in names and lists
    "German": frozenset(
        "der das dem den des ein eine einer eines einem einen und oder aber von zu zum zur pro für mit ohne über "
        "ist sind waren sein wird werden wurde wurden hat haben hatte kann können könnte soll sollte muss darf "
        "wer wem wen wessen wann wo warum wieso weshalb wie welche welcher welches welchen welchem dies diese "
        "dieser dieses diesen es ich du er sie wir ihr mein meine meinen dein deine unser nicht kein keine ja nein "
        "bitte danke hallo viel viele mehr wenig wenigsten meisten als wenn dann im ins am beim auf aus bei nach "
        "gib zeig zeige sag schreib schreibe erkläre erklär übersetze fasse nenne mach mache finde vergleiche "
        "gibt noch auch nur schon mal mir mich dir dich uns".split()
    ) - {"am", "des"},
}
# Dutch, French, Spanish, Italian, Portuguese share words with the lists above ("wat is", "des").
_OTHER = frozenset(
    "wat het een van voor niet zijn deze le la les un une est et que qui dans pour avec pas vous nous quel quelle "
    "el una y por para con cómo qué cuál es il lo gli che di per come sono o os as não uma em".split()
) - {"es", "o", "as", "come", "per"}

_NOT_THE_USERS_WORDS = re.compile(
    r"```.*?(?:```|$)|`[^`]*`|(?:https?://|www\.)\S+|\S+\.\w{2,5}\b"  # code, addresses, file names
    r"|\"[^\"]*\"|„[^“”\"]*[“”\"]|“[^”]*”|«[^»]*»|»[^«]*«|(?<!\w)['‘‚][^'’‘]*['’‘](?!\w)",
    re.DOTALL,
)
_EDGE_WORDS = 8


def _language_of(words: list[str]) -> Optional[str]:
    if any(word in _OTHER for word in words):
        return "other"
    hits = {name: sum(word in known for word in words) for name, known in _WORDS.items()}
    hits["German"] += sum(bool(re.search("[äöüß]", word)) for word in words)
    best, other = sorted(hits, key=lambda name: -hits[name])
    return best if hits[best] > 2 * hits[other] else ("other" if hits[other] else None)


def question_language(message: str) -> Optional[str]:
    """"English" or "German", or None when unclear: another language, mixed, or too short.

    Beginning, end and whole must agree: "Fasse das zusammen: <English text>" is unclear.
    """
    text = _NOT_THE_USERS_WORDS.sub(" ", (message or "").lower().replace("’", "'"))
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text)
    found = {_language_of(part) for part in (words, words[:_EDGE_WORDS], words[-_EDGE_WORDS:])} - {None}
    return found.pop() if len(found) == 1 and "other" not in found else None


_LANGUAGE_NAMES = {
    "English": "english englisch englische",
    "German": "german deutsch deutsche",
    "French": "french französisch",
    "Spanish": "spanish spanisch",
    "Italian": "italian italienisch",
    "Portuguese": "portuguese portugiesisch",
    "Dutch": "dutch niederländisch holländisch",
    "Polish": "polish polnisch",
    "Turkish": "turkish türkisch",
}
_LANGUAGE_BY_NAME = {name: language for language, names in _LANGUAGE_NAMES.items() for name in names.split()}
_ANSWER = r"(?:answer\w*|respond\w*|respons\w*|repl(?:y|ies)|antwort\w*|beantwort\w*)"
_IN_LANGUAGE = rf"(?:in|auf)\s+(?P<{{}}>{'|'.join(_LANGUAGE_BY_NAME)})\b"
_WISH = re.compile(
    rf"\b{_ANSWER}\b[^.?!\n]{{0,40}}\b{_IN_LANGUAGE.format('after')}"
    rf"|\b{_IN_LANGUAGE.format('before')}[^.?!\n]{{0,20}}\b{_ANSWER}\b"
)
# "Warum antwortest du auf Englisch?", "don't answer in English", "how do I answer him in German?"
_NO_WISH = re.compile(r"\b(?:why|warum|wieso|weshalb|not|nicht|never|nie|how|wie)\b|n't\b")
_LASTING = re.compile(
    r"\b(?:always|from now on|immer|ab jetzt|ab sofort|von jetzt an|künftig|zukünftig|in zukunft|in future|in the future)\b"
)


def _wish(text: str) -> tuple[Optional[str], bool]:
    """(language the user wants answers in, whether for all answers)."""
    text = text.lower().replace("’", "'")
    match = _WISH.search(text)
    if not match:
        return None, False
    start = max(text.rfind(mark, 0, match.start()) for mark in ".?!\n") + 1
    if _NO_WISH.search(text[start:match.end()]):
        return None, False
    return _LANGUAGE_BY_NAME[match["after"] or match["before"]], bool(_LASTING.search(text))


def answer_language(message: str, earlier: List[str], memories: List[str]) -> tuple[Optional[str], bool]:
    """(language to answer in, whether the user asked for it). (None, False) when unclear.

    ``earlier`` are the user's earlier messages, ``memories`` what is remembered about them.
    """
    language, _ = _wish(message)
    if language:
        return language, True
    for text in reversed(earlier):
        language, lasting = _wish(text)
        if language:
            # "Answer in English: ..." may have been for that one message: the model decides.
            return (language, True) if lasting else (None, False)
    for text in memories:
        language, _ = _wish(text)
        if language:
            return language, True
    return question_language(message), False


def in_another_language(language: str, texts: List[Any]) -> bool:
    """True when one of the texts clearly isn't in ``language``."""
    return any(question_language(text) not in (None, language) for text in texts if isinstance(text, str))
