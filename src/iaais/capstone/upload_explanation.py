"""Read-only explanations of the evidence used in MetaMotion playback."""
import re

from .grounding import Evidence, synthesize


# Use fixed exercise names for prompts so imported labels remain data in the UI.
EXERCISE_NAMES = {
    "back squat": "back squat",
    "backsquat": "back squat",
    "barbell row": "barbell row",
    "bench": "bench press",
    "bench press": "bench press",
    "benchpress": "bench press",
    "bent over row": "bent over row",
    "dead": "deadlift",
    "deadlift": "deadlift",
    "ohp": "overhead press",
    "overhead press": "overhead press",
    "press": "press",
    "rest": "rest",
    "row": "row",
    "squat": "squat",
}

REP_WORD = r"rep(?:etition)?s?"
REP_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh",
                "eighth", "ninth", "tenth")
REP_NUMBER = r"-?\d+(?:st|nd|rd|th)?|" + "|".join((*REP_ORDINALS, "last"))


def _exercise_name(label):
    if label:
        return EXERCISE_NAMES.get(" ".join(label.casefold().replace("_", " ").split()))
    return None


def _rep_facts(recording):
    saved = recording.get("saved_reps")
    count = len(recording["peaks"])
    facts = []
    if saved is not None:
        facts.append(f"You saved a rep count of {saved}.")
    if count:
        facts.append(f"The wrist signal showed {count} estimated rep peaks.")
    elif saved is not None:
        facts.append("The wrist signal had no estimated rep peaks.")
    else:
        facts.append("The rep count is unknown.")
    return " ".join(facts)


def _rep_answer(question, previous, recordings):
    """Read exact rep counts and marker times directly from the playback data."""
    asked_time = re.search(r"\b(when|where|times?|timestamps?|timing|intervals?|gaps?|spacing|apart)\b", question, re.I)
    asked_count = re.search(r"\b(how many|counts?)\b", question, re.I)
    asked_average = asked_time and re.search(
        rf"\b(?:average|mean|apart|spacing)\b|\bbetween\s+(?:each\s+)?{REP_WORD}\b(?!\s+#?\d)",
        question, re.I,
    )
    rep_pattern = rf"\b{REP_WORD}\b"
    markers = re.search(r"\b(?:peaks?|markers?)\b", question, re.I)
    subject = question
    if not (markers or re.search(rep_pattern, question, re.I)):
        if not (previous and asked_time and re.search(rep_pattern, previous, re.I)):
            return None
        subject = f"{question} {previous}"
    if not (asked_time or asked_count or markers):
        return None

    set_pattern = r"\bset\s*#?\s*(\d+)\b"
    requested_sets = {int(number) for number in re.findall(set_pattern, question, re.I)}
    if not requested_sets and subject != question:
        requested_sets = {int(number) for number in re.findall(set_pattern, previous, re.I)}
    if not requested_sets <= {recording["set_number"] for recording in recordings}:
        return "Choose the requested set in the review or comparison controls first.", "playback_evidence", ()
    selected = tuple(recording for recording in recordings
                     if not requested_sets or recording["set_number"] in requested_sets)

    rep_match = re.search(rf"{rep_pattern}\s+(?:number\s+)?#?\s*({REP_NUMBER})\b|"
                          rf"\b({REP_NUMBER})\s+{rep_pattern}", subject, re.I)
    ordinal = (rep_match[1] or rep_match[2]).lower() if rep_match else None
    answers = []
    sources = []
    for recording in selected:
        seconds = recording["peaks"]
        if asked_average:
            if len(seconds) >= 2:
                average = (seconds[-1] - seconds[0]) / (len(seconds) - 1)
                answer = f"The average time between estimated rep peaks was {average:.1f} seconds."
            else:
                detected = "one estimated rep peak" if seconds else "no estimated rep peaks"
                answer = f"I found {detected}. At least two peaks are needed to estimate the time between reps."
        elif asked_count and not asked_time:
            answer = _rep_facts(recording)
        elif not seconds:
            answer = "The wrist signal had no estimated rep peaks to time."
        elif ordinal:
            if ordinal == "last":
                rep = len(seconds)
            elif ordinal in REP_ORDINALS:
                rep = REP_ORDINALS.index(ordinal) + 1
            else:
                rep = int(re.match(r"-?\d+", ordinal)[0])
            if 1 <= rep <= len(seconds):
                answer = f"Estimated rep {rep} peaks at {seconds[rep - 1]:.1f} seconds into playback."
            else:
                answer = f"Estimated rep {rep} has no marker. Playback shows {len(seconds)} estimated rep peaks."
        else:
            times = ", ".join(f"{second:.1f}" for second in seconds[:12])
            answer = f"Estimated rep peaks occur at {times} seconds into playback."
            if len(seconds) > 12:
                answer += f" These are the first 12 of {len(seconds)} markers."
        number = recording["set_number"]
        sources.append(f"SET-{number}")
        answers.append(f"Set {number} · {answer} [{sources[-1]}]")
    return "\n\n".join(answers), "playback_evidence", tuple(sources)


def _set_evidence(recording, *, label_only, compare):
    number = recording["set_number"]
    exercise = _exercise_name(recording["exercise"])
    match = _exercise_name(recording["match"])
    source = recording["source"]
    if source == "saved":
        label = f"{exercise} saved by you" if exercise else "a label saved by you"
    elif source == "filename":
        label = f"{exercise} from its filename" if exercise else "an exercise hint from its filename"
    elif source == "motion":
        label = f"{exercise} from similar wrist recordings" if exercise else "an exercise from similar wrist recordings"
    else:
        label = "exercise unknown"

    if source == "motion":
        matching = ""
    elif match:
        matching = f" Motion resembles a reference labeled {match}."
    elif recording["match"]:
        matching = " Motion resembles a labeled reference."
    else:
        matching = " There is no clear match to a labeled reference."

    client = f"Set {number}: {label}.{matching}"
    if label_only and not compare and source == "motion" and exercise:
        client = (
            f"The suggested exercise for Set {number} is {exercise} because "
            f"the wrist motion is similar to recordings labeled {exercise}."
        )
    if not label_only:
        client += f" Duration: {recording['duration']:.1f} seconds. {_rep_facts(recording)}"
    return Evidence(f"SET-{number}", client, client)


def explain_upload(question, primary, comparison, generator, *, previous_question=None, generator_factory=None):
    """Explain one or two selected sets from their current review evidence."""
    question = question.strip()
    recordings = (primary, comparison) if comparison is not None else (primary,)
    playback_answer = _rep_answer(question, previous_question, recordings)
    if playback_answer is not None:
        return playback_answer
    if previous_question and re.search(r"\b(it|that|they|them|those|again)\b|^why[?!.]*$", question, re.I):
        previous = " ".join(previous_question.split())[:160]
        question = f"Previous question: {previous}\nFollow-up: {question}"
    asks_about_label = re.search(r"\b(exercises?|labels?|hints?|suggest\w*|resemble|filename)\b", question, re.I)
    asks_about_timing = re.search(r"\b(reps?|repetitions?|counts?|duration|tempo|seconds|timing|how long)\b", question, re.I)
    label_only = bool(asks_about_label and not asks_about_timing)
    cards = tuple(
        _set_evidence(recording, label_only=label_only, compare=comparison is not None)
        for recording in recordings
    )
    if label_only and any(recording["source"] != "motion" for recording in recordings):
        text, _, ids = synthesize(cards, (), "Client", 1, None, question=question)
        return text, "label_evidence", ids
    if generator is None and generator_factory is not None:
        generator = generator_factory()
    guide = () if label_only else (
        (
            "UPLOAD",
            "scope",
            "The exercise suggestion and rep peaks are estimates. "
            "Use the evidence to describe wrist movement. "
            "Review priority and exercise technique are unknown.",
        ),
    )
    text, status, ids = synthesize(cards, guide, "Client", 1, generator, question=question)
    if status == "model_explanation":
        explanation, separator, sources = text.rpartition("\n\n**Workout evidence**\n\n")
        explanation = "\n\n".join(dict.fromkeys(explanation.split("\n\n")))
        text = explanation + separator + sources
    return text, status, ids
