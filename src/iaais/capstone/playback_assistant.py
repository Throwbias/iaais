"""Resolve assistant playback commands against estimated markers in the active workout day."""
from dataclasses import dataclass
import re

from .upload_explanation import REP_ORDINALS, REP_WORD


ORDINALS = {word: index for index, word in enumerate(REP_ORDINALS, 1)}
ORDINALS.update({word: index for index, word in enumerate(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 1,
)})
MARKER = r"-?\d+(?:st|nd|rd|th)?|" + "|".join(ORDINALS) + "|last|next|previous"
PLAYBACK = re.compile(
    r"\b(?:show|play|watch|see|open|view|jump|seek|skip|scrub|replay|rewind|go (?:back )?to|take me (?:back )?to)\b"
)
INFORMATION = re.compile(
    r"\b(?:how many|how long|how much|what time|when|explain|why|times?|counts?|"
    r"timestamps?|timing|spacing|compare|average)\b"
)
AGAIN = re.compile(r"\b(?:again|replay|(?:same|that) rep|same one)\b")
ENTITY = re.compile(
    rf"\b(set|{REP_WORD})\s*(?:number\s+)?#?\s*({MARKER})\b|"
    rf"\b({MARKER})\s+(set|{REP_WORD})\b"
)
ACTION_PROMPT = (
    "You choose an action for a workout playback assistant. "
    "Choose the action the user requested. Reply with only its number."
)


@dataclass(frozen=True, slots=True)
class PlaybackReply:
    set_number: int | None
    rep_number: int | None
    seconds: float | None
    text: str
    source: str
    replay: bool = False


def _clarify(text):
    return PlaybackReply(None, None, None, text, "clarification")


def _ordinal(value):
    if value in ORDINALS:
        return ORDINALS[value]
    return int(re.match(r"-?\d+", value)[0])


def _choose_playback(question, target_set, rep, modes, generator_factory):
    if generator_factory is None:
        return None
    try:
        generator = generator_factory()
        if generator is None:
            return None
        actions = [
            f"{'Play' if replay else 'Jump to and pause at'} rep {rep} in Set {target_set}."
            for replay in modes
        ]
        actions.append("Ask which rep to show.")
        options = "\n".join(f"Action {index}: {action}" for index, action in enumerate(actions, 1))
        choices = f"{options}\nRequest: {question}\nAction number:"
        if hasattr(generator, "_inputs"):
            # Score the option tokens directly. Arbitrary generated text
            # cannot become a command or supply a timestamp.
            inputs = generator._inputs(ACTION_PROMPT, choices)
            token_ids = [
                generator.tokenizer.encode(str(i), add_special_tokens=False)[0]
                for i in range(1, len(actions) + 1)
            ]
            with generator.torch.inference_mode():
                logits = generator.model(**inputs).logits[0, -1, token_ids]
            choice = int(logits.argmax())
        else:
            output = generator.generate(ACTION_PROMPT, choices, max_new_tokens=6)
            match = re.fullmatch(r"([1-3])[.)]?", output.strip())
            choice = int(match[1]) - 1 if match else len(modes)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError):
        return None
    return modes[choice] if choice < len(modes) else None


def resolve_playback_command(question, *, current_set, sets, last_seek=None, generator_factory=None):
    """Return a concrete seek, a clarification, or None for an informational question."""
    request = " ".join(question.lower().split())
    repeat = AGAIN.search(request)
    if (INFORMATION.search(request)
            or re.search(r"\b(?:do not|don't|never)\b", request)
            or not (PLAYBACK.search(request) or request in ("again", "again?", "again!"))):
        return None
    named_sets, named_reps = set(), set()
    for noun, value, prior_value, following_noun in ENTITY.findall(request):
        names = named_sets if (noun or following_noun) == "set" else named_reps
        names.add(value or prior_value)
    if not (named_reps or repeat or named_sets or re.search(rf"\b{REP_WORD}\b", request)):
        return None
    multiple = re.search(rf"\b(?:or|and)\s+#?\s*(?:{MARKER})\b", request)
    if len(named_sets) > 1 or len(named_reps) > 1 or multiple:
        return _clarify("Which one should I open? Tell me one set and rep, such as “Set 2, rep 3.”")

    set_ref = next(iter(named_sets), None)
    rep_ref = next(iter(named_reps), None)
    repeating = bool(repeat and rep_ref is None)
    target_set = current_set
    if set_ref == "last":
        target_set = max(sets, default=current_set)
    elif set_ref in ("next", "previous"):
        target_set += 1 if set_ref == "next" else -1
    elif set_ref:
        target_set = _ordinal(set_ref)
    elif repeating and last_seek:
        target_set = last_seek[0]

    if target_set not in sets:
        return _clarify(f"Set {target_set} is unavailable for this workout day. Which set should I open?")
    if repeating:
        if last_seek is None:
            return _clarify("Which rep should I show? Try “Show me rep 3 in Set 2.”")
        rep = last_seek[1]
    elif rep_ref == "last":
        rep = len(sets[target_set])
    elif rep_ref in ("next", "previous"):
        if not last_seek or last_seek[0] != target_set:
            return _clarify(f"Which rep in Set {target_set} should I open?")
        rep = last_seek[1] + (1 if rep_ref == "next" else -1)
    elif rep_ref:
        rep = _ordinal(rep_ref)
    else:
        return _clarify(f"Which rep in Set {target_set} should I open?")

    markers = sets[target_set]
    if not markers:
        return _clarify(f"Set {target_set} has no estimated rep markers. You can still play or scrub its recording.")
    if not 1 <= rep <= len(markers):
        return _clarify(f"Set {target_set} has {len(markers)} estimated rep markers. Which rep should I open?")

    seconds = markers[rep - 1]
    replay = bool(repeat or re.search(r"\b(?:play|watch)\b", request))
    explicit_jump = re.search(r"\b(?:jump|seek|skip|scrub|go (?:back )?to|take me (?:back )?to)\b", request)
    modes = (replay,) if replay or explicit_jump else (False, True)
    selected_mode = _choose_playback(question, target_set, rep, modes, generator_factory)
    if selected_mode is not None:
        replay = selected_mode
    text = (
        f"Replaying Set {target_set}, estimated rep {rep}. The peak is at {seconds:.1f} seconds."
        if replay else f"Opened Set {target_set}, estimated rep {rep}, at {seconds:.1f} seconds."
    )
    return PlaybackReply(
        target_set, rep, seconds, text, "model" if selected_mode is not None else "evidence", replay,
    )
