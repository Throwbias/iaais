"""Describe the module outputs the Streamlit walkthrough actually observed."""

from .demo_data import RATE


MODULE_ROLES = (
    ("Foundation", "Sets up a scoped session and its sensor inputs."),
    ("Search Engine", "Uses A* to find a path through the open review actions."),
    ("Knowledge Base", "Tracks proposals and human confirmations as separate facts."),
    ("Planner", "Turns the search result into an ordered review queue."),
    ("Uncertainty Module", "Retains the full distribution of possible exercise labels."),
    ("Classifier", "Suggests an exercise from the sensor features."),
    ("Pattern Recognizer", "Flags a sensor window that differs from the reference pattern."),
    ("Neural Perception", "Encodes a clean demo window as a diagnostic feature vector."),
    ("Language", "Checks the requested window and routes the question."),
    ("Vision", "Classifies a synthetic pose drawn from the fixture’s reference label."),
    ("Expert Module", "Applies review rules and records the reason for their outcome."),
    ("Decision Agent", "Chooses how the app should handle a proposed label."),
    ("Generative Interface", "Answers the question using the available evidence."),
)


def _plan_outputs(plan):
    if plan is None:
        return "No search needed. All windows are reviewed.", "The review queue is empty."
    search = f"{plan.status.value.replace('_', ' ').capitalize()} · {plan.expanded_nodes} states expanded"
    if plan.success:
        queue = " → ".join(action.name.removeprefix("review ") for action in plan.actions)
    else:
        queue = "No review order available."
    return search, queue


def _knowledge_output(session, window):
    proposed = None
    confirmed = None
    for fact in reversed(session.base.facts):
        if not fact.active or not fact.arguments or fact.arguments[0] != window:
            continue
        if fact.predicate == "window_estimate" and proposed is None:
            proposed = fact.arguments[1]
        elif fact.predicate == "human_confirmed" and confirmed is None:
            confirmed = fact.arguments[1]
    estimate = f"Proposed {proposed}" if proposed else "Awaiting a proposal"
    confirmation = f"confirmed {confirmed}" if confirmed else "awaiting human confirmation"
    return f"{estimate} · {confirmation} · session revision {session.revision}"


def _language_output(route):
    if route["message"]:
        return route["message"]
    intents = ", ".join(intent.replace("_", " ") for intent in route["intents"])
    window = f" for {route['window']}" if route["window"] else ""
    return f"Routed {intents}{window}"


def _generation_output(reply):
    modes = {
        "model_explanation": "Local model generated an explanation",
        "template_model_unavailable": "Evidence summary · local model unavailable",
        "template_model_error": "Evidence summary · model error",
        "template_candidate_rejected": "Evidence summary · output failed evidence checks",
        "no_verified_evidence": "No verified evidence",
        "clarification_or_scope": "Question returned a scope or clarification message",
    }
    mode = modes.get(reply.status, reply.status.replace("_", " "))
    return f"{mode} · sources {', '.join(reply.citations)}" if reply.citations else mode


def demo_module_rows(session, window, analysis, plan, reply, image, image_error):
    """Return each course module's observed output for the synthetic walkthrough."""
    prediction, pattern, belief, review, decision = analysis
    row = session.windows[window]
    search, queue = _plan_outputs(plan)
    distribution = " · ".join(
        f"{label} {probability:.1%}" for label, probability in belief.posterior.probabilities.items()
    )
    probe = session.sensor_probes.get(window)
    if probe is not None:
        dimensions, norm = probe
        neural = f"{dimensions} features · vector norm {norm:.3f} · diagnostic"
    elif row.corrupted:
        neural = "Skipped for the corrupted fixture."
    else:
        neural = "Sensor encoder unavailable."
    if image is not None:
        vision = f"{image.label} · score {image.confidence:.1%} · uncalibrated image diagnostic"
    else:
        vision = image_error or "Image diagnostic unavailable."
    pattern_result = {
        True: "Unusual pattern flagged",
        False: "No unusual pattern flagged",
        None: "Anomaly score unavailable",
    }[pattern.anomaly_flag]
    if pattern.score is not None:
        pattern_result += f" · score {pattern.score:.3f}"
        if pattern.threshold is not None:
            pattern_result += f" · threshold {pattern.threshold:.3f}"
    expert = " · ".join((*review.rules, *(reason.replace("_", " ") for reason in review.reasons)))
    outcomes = (
        f"{window} · {len(row.signal)} samples at {RATE} Hz · synthetic fixture",
        search,
        _knowledge_output(session, window),
        queue,
        distribution,
        f"{prediction.label} · {prediction.confidence:.1%} classifier confidence",
        pattern_result,
        neural,
        _language_output(session.last_route),
        vision,
        expert,
        f"{decision.action.replace('_', ' ').capitalize()} · Human confirmation required for the demo",
        _generation_output(reply),
    )
    return [
        {"Module": module, "Role": role, "Observed output": output}
        for (module, role), output in zip(MODULE_ROLES, outcomes, strict=True)
    ]


def refresh_review_rows(session, window, existing_rows, plan):
    """Refresh the live review outputs and keep the prior analysis for inspection."""
    search, queue = _plan_outputs(plan)
    updates = {"Search Engine": search, "Planner": queue,
               "Knowledge Base": _knowledge_output(session, window)}
    return [
        {**row, "Observed output": updates[row["Module"]]} if row["Module"] in updates else row
        for row in existing_rows
    ]


def upload_module_rows():
    """Describe the paths used by MetaMotion upload without implying model reuse."""
    coverage = (
        ("Both workflows", "Validates ZIP pairs and aligns native sensor timestamps."),
        ("Course demo", "The upload review sequence follows recording time."),
        ("Course demo", "Uploads keep confirmed labels in the session and can export reusable motion references."),
        ("Course demo", "Save & next selects the next unsaved recording in time order."),
        ("Course demo", "The wrist matcher can abstain when references are inconclusive. It supplies no calibrated probability."),
        ("Course demo", f"Uploads use a nearest-reference wrist matcher. Classifier calibration uses synthetic {RATE} Hz trunk windows."),
        ("Course demo", "The player estimates rep peaks from repeating wrist movement. Anomaly scoring uses the course fixture."),
        ("Course demo", "The diagnostic encoder uses the fixed-rate synthetic fixture."),
        ("Course demo", "An upload question is scoped to the sets you select in the app."),
        ("Course demo", "The upload sketch illustrates an exercise using wrist timing. The image model uses a separate synthetic pose."),
        ("Course demo", "Uploads check sensor quality and identify the source of the exercise suggestion."),
        ("Course demo", "Every uploaded entry requires an explicit save."),
        ("Both workflows", "SmolLM2 can explain selected set evidence. The app shows an evidence summary when generation is unavailable."),
    )
    return [
        {"Module": module, "Where it runs": scope, "Upload behavior": behavior}
        for (module, _), (scope, behavior) in zip(MODULE_ROLES, coverage, strict=True)
    ]
