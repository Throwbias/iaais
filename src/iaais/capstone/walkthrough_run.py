"""Run the synthetic walkthrough and report the work as it happens."""
from dataclasses import dataclass
from time import perf_counter

from .demo_data import RATE
from .module_walkthrough import demo_module_rows


ANALYSIS_STAGES = (
    "Classifier", "Pattern Recognizer", "Uncertainty Module", "Knowledge Base",
    "Expert Module", "Decision Agent",
)
TIMING_STAGES = {
    "Language": ("Language",),
    "Window analysis": ANALYSIS_STAGES,
    "Classifier + Pattern Recognizer": ("Classifier", "Pattern Recognizer"),
    "Uncertainty": ("Uncertainty Module",),
    "Knowledge Base": ("Knowledge Base",),
    "Expert": ("Expert Module",),
    "Decision Agent": ("Decision Agent",),
    "Planner → A* Search": ("Planner", "Search Engine"),
    "Generative Interface": ("Generative Interface",),
    "Neural Perception": ("Neural Perception",),
    "Vision": ("Vision",),
}
OPTIONAL_DIAGNOSTICS = {"Neural Perception", "Vision"}
FALLBACK_DETAILS = {
    "template_model_unavailable": "The evidence summary is ready. The local model is unavailable.",
    "template_model_error": "The evidence summary is ready after a model error.",
    "template_candidate_rejected": "The evidence summary is ready. The model reply failed its evidence checks.",
}


@dataclass(frozen=True)
class WalkthroughStory:
    suggested_exercise: str | None
    scores: tuple[tuple[str, float], ...]
    unusual_pattern: bool | None
    review_reasons: tuple[str, ...]
    decision: str | None
    review_order: tuple[str, ...] | None
    confirmed_exercise: str | None
    summary: str | None
    review_note: str | None


def walkthrough_story(session, window):
    """Show the current revision’s observed results without running more inference."""
    analysis = session.analysis.get((window, session.revision))
    saved = session.confirmed.get(window)
    plan = session._plan_result
    if plan is not None and plan.success:
        order = tuple(action.name.removeprefix("review ") for action in plan.actions)
    elif len(session.confirmed) == len(session.windows):
        order = ()
    else:
        order = None

    labels = {"BackSquat": "back squat", "BenchPress": "bench press", "Rest": "rest"}
    saved_text = f"You saved {labels.get(saved, saved)} for this set." if saved else None
    if analysis is None:
        return WalkthroughStory(None, (), None, (), None, order, saved, saved_text, None)

    prediction, pattern, belief, review, decision = analysis
    scores = tuple(belief.posterior.probabilities.items())
    if pattern.anomaly_flag is True:
        note = "This sensor pattern was unusual. Check the recording before saving."
    elif "quality:clipped" in review.reasons:
        note = "Some sensor readings are clipped. Check the recording before saving."
    elif "outside_training_range" in review.reasons:
        note = "Some readings are outside the range used to train the app. Check the recording before saving."
    elif pattern.anomaly_flag is None:
        note = "The app couldn’t compare this sensor pattern. Check the recording before saving."
    else:
        note = "Confirm the exercise after you check the recording."
    suggested = labels.get(prediction.label, prediction.label).capitalize()
    summary = f"{suggested} is the leading suggestion. {saved_text or note}"
    return WalkthroughStory(prediction.label, scores, pattern.anomaly_flag, review.reasons,
                            decision.action, order, saved, summary, note)


def _result_detail(module, result):
    if module == "Language":
        intents, entities, message = result
        return message or f"Routed {len(intents)} requests for {entities['window_id']}."
    if module == "Classifier + Pattern Recognizer":
        prediction, anomaly, _, _ = result
        pattern = {
            True: "Unusual pattern flagged.",
            False: "No unusual pattern flagged.",
            None: "Anomaly score unavailable.",
        }[anomaly.anomaly_flag]
        return f"{prediction.label} · {prediction.confidence:.1%} classifier confidence. {pattern}"
    if module == "Uncertainty":
        return " · ".join(f"{label} {probability:.1%}"
                          for label, probability in result.posterior.probabilities.items())
    if module == "Knowledge Base":
        return "Stored a proposed exercise with its source recording."
    if module == "Expert":
        return " · ".join((*result.rules, *(reason.replace("_", " ") for reason in result.reasons)))
    if module == "Decision Agent":
        return f"{result.action.capitalize()} · human confirmation required."
    if module == "Planner → A* Search":
        return f"{result.expanded_nodes} states expanded · {len(result.actions)} review actions."
    if module == "Neural Perception":
        dimensions, norm = result
        return f"{dimensions} features · vector norm {norm:.3f}."
    if module == "Vision":
        return f"{result.label} · {result.confidence:.1%} uncalibrated image score."
    if module == "Generative Interface":
        return "The local model generated an explanation from the workout evidence."
    return None


def run_walkthrough(session, window, report):
    """Return the walkthrough report and emit progress for its real execution.

    The callback receives module names, state, elapsed milliseconds, and an
    optional detail. Coupled operations report one measured group.
    """
    reported_modules = set()

    def on_timing(module, status, elapsed, result):
        if module not in TIMING_STAGES:
            return
        modules = TIMING_STAGES[module]
        detail = None
        if status in ("cached", "skipped"):
            # The question may call a method again after computing its result.
            modules = tuple(name for name in modules if name not in reported_modules)
            if not modules:
                return
            if status == "cached":
                if module == "Planner → A* Search" and not result.success:
                    status, detail = "failed", "The previous A* run did not produce a review plan."
                else:
                    detail = (_result_detail(module, result) if result is not None else
                              "Reused this window’s analysis for the current session revision.")
            elif module == "Neural Perception":
                detail = "The selected fixture has a corrupted sensor signal."
            else:
                detail = "All demo windows have been reviewed."
        elif status == "failed" and module in OPTIONAL_DIAGNOSTICS:
            status, detail = "unavailable", "The optional diagnostic could not run."
        elif status == "ok":
            status = "complete"
            if module == "Generative Interface" and result[1] != "model_explanation":
                status = "fallback"
                detail = FALLBACK_DETAILS.get(result[1], "The available workout evidence is ready.")
            elif module == "Planner → A* Search" and not result.success:
                status, detail = "failed", "A* did not produce a review plan."
            else:
                detail = _result_detail(module, result)
        reported_modules.update(modules)
        report(modules, status, elapsed, detail)

    report(("Foundation",), "running", None, None)
    start = perf_counter()
    try:
        fixture = session.windows[window]
    except KeyError:
        report(("Foundation",), "failed", None, "The requested demo window is unavailable.")
        raise
    milliseconds = round((perf_counter() - start) * 1000, 2)
    report(("Foundation",), "complete", milliseconds,
           f"Loaded {len(fixture.signal)} synthetic sensor samples at {RATE} Hz for {window}.")

    with session.observe_timing(on_timing):
        question = f"Classify {window} and explain uncertainty and plan review for DEMO"
        reply = session.ask(question, "Coach")
        analysis = session.analyze_window(window)
        plan = session.review_plan()
        session.inspect_sensor(window)
        image, image_error = None, None
        try:
            image = session.inspect_image(window)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            image_error = str(exc)
    rows = demo_module_rows(session, window, analysis, plan, reply, image, image_error)
    return session.revision, window, rows, reply, image is not None
