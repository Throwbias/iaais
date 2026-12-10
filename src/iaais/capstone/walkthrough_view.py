"""Present the synthetic review as a short workout journal."""
from html import escape

from .module_walkthrough import MODULE_ROLES

STAGE_MODULES = {
    "Recording": ("Foundation", "Language"),
    "Exercise suggestion": ("Classifier", "Uncertainty Module"),
    "Review note": ("Pattern Recognizer", "Expert Module", "Decision Agent"),
    "Review queue": ("Knowledge Base", "Planner", "Search Engine"),
    "Explanation": ("Generative Interface",),
}
STEPS = tuple(STAGE_MODULES)
STEP_LABELS = {
    "Recording": "Find the recording",
    "Exercise suggestion": "Suggest an exercise",
    "Review note": "Check for review",
    "Review queue": "Update the queue",
    "Explanation": "Explain the result",
    "Neural Perception": "Run the extra signal check",
    "Vision": "Check the sample pose",
}
STATUS_LABELS = {
    "running": "Running",
    "complete": "Complete",
    "cached": "Used the earlier result",
    "skipped": "Skipped",
    "unavailable": "Unavailable",
    "failed": "Failed",
    "fallback": "Used the available evidence",
    "updated": "Updated after confirmation",
}


def exercise_label(value):
    return {"BackSquat": "Back squat", "BenchPress": "Bench press", "Rest": "Rest"}.get(
        value, value or "Unknown"
    )


def journal_card(window, title, description=None, body=""):
    lead = f'<p class="journal-lead">{escape(description)}</p>' if description else ""
    return (
        '<section class="journal-card">'
        f'<span class="journal-window">{escape(window)}</span>'
        f"<h2>{escape(title)}</h2>{lead}{body}</section>"
    )


def run_progress_html(window, states, modules=(), error=None):
    lead_module = modules[0] if modules else None
    stage = next((name for name, group in STAGE_MODULES.items() if lead_module in group), lead_module)
    title = STEP_LABELS.get(stage, "Prepare the walkthrough")
    if error is not None:
        title = "The walkthrough stopped"
    count = sum(status != "running" for status in states.values())
    return (
        '<section class="journal-run" data-phase="failed" role="status">' if error is not None
        else '<section class="journal-run" data-phase="running" role="status">'
    ) + (
        f'<span class="journal-window">{escape(window)}</span><h2>{escape(title)}</h2>'
        + (f'<p class="journal-lead">{escape(error)}</p>' if error else "")
        + f'<progress class="journal-run-progress" aria-label="Review progress" '
        f'value="{count}" max="{len(MODULE_ROLES)}"></progress></section>'
    )


def suggestion_html(window, story):
    scores = []
    for label, score in sorted(story.scores, key=lambda item: item[1], reverse=True):
        pct = f"{score:.1%}"
        scores.append(
            f'<div><p class="journal-score-label"><strong>{escape(exercise_label(label))}</strong>'
            f'<span>{pct}</span></p><div class="journal-score" aria-hidden="true">'
            f'<span style="--amount:{score:.2%}"></span></div></div>'
        )
    return journal_card(
        window, f"Looks like {exercise_label(story.suggested_exercise).lower()}",
        "Here’s how the model scored each possible label.",
        f'<div class="journal-scores">{"".join(scores)}</div>',
    )


def review_html(window, story):
    pattern_note = {
        True: "Unusual sensor pattern flagged",
        False: "No unusual sensor pattern flagged",
        None: "The sensor pattern could not be compared",
    }[story.unusual_pattern]
    handoff = {
        "review": "You review and confirm the exercise",
        "defer": "Wait for more evidence",
        "ask": "Ask for more information",
    }.get(story.decision, "Check the recording before saving")
    flag = "flag" if story.unusual_pattern or story.review_reasons else "normal"
    notes = (
        '<ul class="journal-notes" aria-label="Review findings">'
        f'<li data-note="{flag}"><strong>Motion check</strong><span>{escape(pattern_note)}</span></li>'
        f'<li><strong>Next step</strong><span>{escape(handoff)}</span></li></ul>'
    )
    return journal_card(window, "Check this recording", story.review_note, notes)


def queue_html(window, story):
    rows = []
    receipt = ""
    if story.confirmed_exercise:
        receipt = (
            f'<p class="journal-receipt"><strong>{escape(window)}</strong> '
            f'Saved as {escape(exercise_label(story.confirmed_exercise).lower())}</p>'
        )
    if story.review_order is not None:
        for queued in story.review_order:
            status = "selected" if queued == window else "waiting"
            text = "This window is waiting for review" if queued == window else "Waiting for review"
            rows.append(
                f'<li data-window="{status}"><strong>{escape(queued)}</strong>'
                f'<span>{text}</span></li>'
            )
    if story.review_order is None:
        note = "The review order is unavailable."
    elif not story.review_order:
        note = "All demo windows are reviewed."
    elif story.confirmed_exercise:
        note = "The saved window has left the queue. Here’s what still needs review."
    else:
        note = "Confirm the exercise below to record your review and update the queue."
    queue = f'<ol class="journal-queue" aria-label="Ordered review queue">{"".join(rows)}</ol>' if rows else ""
    return journal_card(window, "Review queue", note, receipt + queue)


def explanation_html(window, story):
    quote = f'<blockquote class="journal-quote">{escape(story.summary)}</blockquote>' if story.summary else ""
    return journal_card(window, "In plain language", body=quote)
