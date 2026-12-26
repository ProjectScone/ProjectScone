"""What a served text conversation, and the OpenAI-compatible route, show their model each turn: ranked passages, block
bytes, the turns added to them, the person's standing directives and the days their relative dates meant."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.errors import InvalidInput
from ..core.timeutil import named_zone
from ..realtime.context import (DEFAULT_CONTEXT_BYTES, DEFAULT_PASSAGES, MAX_CONTEXT_BYTES, MAX_PASSAGES,
                                MIN_CONTEXT_BYTES)
from ..retrieval.session_turns import MAX_RADIUS

if TYPE_CHECKING:
    from .config import Settings

CONTEXT_VARIABLES = ("SCONE_CONVERSATIONS_PASSAGES", "SCONE_CONVERSATIONS_CONTEXT_BYTES",
                     "SCONE_CONVERSATIONS_SESSION_TURNS", "SCONE_CONVERSATIONS_PERSON_TURNS",
                     "SCONE_CONVERSATIONS_DIRECTIVES", "SCONE_CONVERSATIONS_TIME_ZONE")
MAX_GROUNDED_CONTEXT_BYTES = 32000


def _changed(settings: Settings) -> dict[str, object]:
    chosen = {"recall_limit": (settings.conversations_passages, DEFAULT_PASSAGES),
              "max_context_bytes": (settings.conversations_context_bytes, DEFAULT_CONTEXT_BYTES),
              "session_turns": (settings.conversations_session_turns, 0),
              "person_turns": (settings.conversations_person_turns, 0),
              "standing_directives": (settings.conversations_directives, False),
              "date_notes": (settings.conversations_time_zone, None)}
    return {option: value for option, (value, default) in chosen.items() if value != default}


def validate_context_settings(settings: Settings) -> None:
    passages, size, turns, person, directives, zone = CONTEXT_VARIABLES
    for name, value, least, most in (
            (passages, settings.conversations_passages, 1, MAX_PASSAGES),
            (size, settings.conversations_context_bytes, MIN_CONTEXT_BYTES, MAX_CONTEXT_BYTES),
            (turns, settings.conversations_session_turns, 0, MAX_RADIUS),
            (person, settings.conversations_person_turns, 0, MAX_PASSAGES)):
        if type(value) is not int or not least <= value <= most:
            raise InvalidInput(f"{name} must be a whole number from {least} to {most}")
    if type(settings.conversations_directives) is not bool:
        raise InvalidInput(f"{directives} must be a boolean")
    if settings.conversations_time_zone is not None:
        try:
            named_zone(settings.conversations_time_zone)
        except InvalidInput as error:
            raise InvalidInput(f"{zone}: {error}") from None
    if not _changed(settings):
        return
    if not settings.conversations_journal and not (settings.chat_url and settings.chat_model):
        raise InvalidInput(f"{', '.join(CONTEXT_VARIABLES)} require SCONE_CONVERSATIONS_JOURNAL, or SCONE_CHAT_URL "
                           "and SCONE_CHAT_MODEL for the OpenAI-compatible route")
    if settings.conversations_tool_mode != "off":
        raise InvalidInput(f"{', '.join(CONTEXT_VARIABLES)} are for ordinary search; tool mode chooses what it reads")
    if settings.adaptive_retrieval and (settings.conversations_session_turns or settings.conversations_person_turns):
        raise InvalidInput(f"{turns} and {person} cannot be combined with SCONE_ADAPTIVE_RETRIEVAL, "
                           "which selects its own passages")
    if settings.answer_grounding and settings.conversations_context_bytes > MAX_GROUNDED_CONTEXT_BYTES:
        raise InvalidInput(f"{size} must be at most {MAX_GROUNDED_CONTEXT_BYTES} with SCONE_ANSWER_GROUNDING, "
                           "whose check also reads the question and history")


def build_context_options(settings: Settings) -> dict[str, object]:
    validate_context_settings(settings)
    return _changed(settings)


def build_openai_chat_options(settings: Settings) -> dict[str, object]:
    return {**build_context_options(settings), "recall_timeout": settings.conversations_recall_timeout}
