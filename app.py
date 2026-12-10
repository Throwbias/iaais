"""Streamlit interface for the IAAIS capstone."""
from dataclasses import replace
from hashlib import sha256
from zipfile import BadZipFile
from pathlib import Path
from time import perf_counter
import json

from collections import Counter

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html

from iaais.sensor_data.playback import playback_data
from iaais.sensor_data.workout import blind_scorecard, describe_recording, exercise_match, parse_library, recording_day
from iaais.sensor_data import load_metamotion_zip
from iaais.uncertainty import ImpossibleEvidenceError, bayesian_update
from iaais.capstone.demo_data import LABELS, TIMES
from iaais.capstone.explain import tree_shap
from iaais.capstone.grounding import configured_generator
from iaais.capstone.module_walkthrough import refresh_review_rows, upload_module_rows
from iaais.capstone.playback_assistant import resolve_playback_command
from iaais.capstone.upload_explanation import explain_upload
from iaais.capstone.walkthrough_run import run_walkthrough, walkthrough_story
from iaais.capstone.walkthrough_view import (
    STAGE_MODULES, STATUS_LABELS, STEPS, exercise_label, explanation_html,
    journal_card, queue_html, review_html, run_progress_html, suggestion_html,
)
from iaais.capstone.workflow import WorkoutSession

st.set_page_config(page_title="IAAIS Workout Review", layout="wide", initial_sidebar_state="auto")
ROOT = Path(__file__).resolve().parent
st.html(ROOT / ".streamlit" / "iaais.css")


@st.cache_resource
def local_generator():
    try:
        return configured_generator()
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def trace(title, seconds, values):
    frame = pd.DataFrame(values, columns=["X", "Y", "Z"], index=seconds)
    frame.index.name = "Seconds"
    st.caption(title)
    st.line_chart(frame, height=170)


def explore_evidence():
    st.write("Could this set be a **squat**? Suppose a wearable sometimes flags a particular motion pattern.")
    st.caption("What-if example: these rates are yours to change, not measurements from the recording. Nothing is saved to your log.")
    prior = st.slider("Before checking the sensor, what percentage of sets are squats?",
                      0, 100, 25, format="%d%%")
    left, right = st.columns(2)
    hit = left.slider("Pattern flagged during squat sets", 0, 100, 80, format="%d%%")
    false_alarm = right.slider("Pattern flagged during other exercises", 0, 100, 20, format="%d%%")
    observation = st.radio("What did the sensor report?", ["Pattern flagged", "No flag"], horizontal=True)
    if observation == "No flag":
        hit, false_alarm = 100 - hit, 100 - false_alarm
    try:
        posterior, evidence = bayesian_update(
            {"target": prior / 100, "other": (100 - prior) / 100},
            {"target": hit / 100, "other": false_alarm / 100},
        )
    except ImpossibleEvidenceError:
        st.info("With these settings this observation never occurs. Change a rate or switch the sensor report.")
        return
    updated = 100 * posterior.probabilities["target"]
    st.metric("Chance this set is a squat", f"{updated:.1f}%",
              delta=f"{updated - prior:+.1f} percentage points from {prior}%", delta_color="off")
    st.write(f"Out of 10,000 sets with those rates, about {round(evidence * 10000):,} would have "
             f"this sensor report. Of those, {prior * hit:,} would be squat sets.")


def show_motion_playback(record, peaks, exercise, seek=None):
    illustrations = {
        "squat": "squat", "back squat": "squat", "backsquat": "squat",
        "bench": "bench press", "bench press": "bench press", "benchpress": "bench press",
        "dead": "deadlift", "deadlift": "deadlift",
        "row": "row", "barbell row": "row", "bent over row": "row",
        "ohp": "overhead press", "overhead press": "overhead press",
    }
    data = playback_data(record, peaks)
    data.update(
        exercise=illustrations.get((exercise or "").strip().lower().replace("_", " "), ""),
        acceleration_unit=record.accelerometer.unit,
        rotation_unit=record.gyroscope.unit,
    )
    if seek:
        data["seek"] = seek
    template = (ROOT / "src/iaais/sensor_data/playback.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    player = template.replace("__PLAYBACK_DATA__", payload)
    if hasattr(st, "iframe"):
        st.iframe(player)
    else:
        html(player, height=405, scrolling=True)


def imported_workout():
    state = st.session_state
    with st.container(key="workout-import"):
        st.title("Review a workout")
        if "archive" not in state:
            st.write("Upload paired MetaMotion sensor files to replay each set and check the exercise and reps.")
        upload = st.file_uploader("Upload a MetaMotion ZIP", type="zip",
                                  key=f"workout-upload-{state.get('workout_upload_version', 0)}")
    if upload is not None:
        digest = sha256(upload.getbuffer()).hexdigest()
        if state.get("archive_id") != digest:
            try:
                archive = load_metamotion_zip(upload)
            except (BadZipFile, ValueError, RuntimeError, OSError) as exc:
                st.error(f"Could not read the archive: {exc}")
            else:
                if archive.recordings or "archive" not in state:
                    state.update(archive_id=digest, archive=archive, archive_name=upload.name,
                                 imported_labels={}, imported_reps={}, recording_analysis={},
                                 imported_edits={}, imported_matches={})
                else:
                    st.error("The replacement ZIP has no reviewable sensor pairs. Your current workout is still open.")
                    with st.expander(f"Replacement import issues ({len(archive.issues)})"):
                        st.table([{"Recording": issue.recording_key, "Reason": issue.reason} for issue in archive.issues])
    if "archive" not in state:
        return

    def clear_workout():
        for field in ("archive_id", "archive", "archive_name", "imported_labels", "imported_reps",
                      "recording_analysis", "imported_edits", "imported_matches", "motion_chat_context",
                      "motion_chat", "motion_last_seek", "motion_seek_pending", "motion_player_seek",
                      "motion_seek_count", "blind_result"):
            state.pop(field, None)
        state.workout_upload_version = state.get("workout_upload_version", 0) + 1

    digest = state.archive_id
    archive = state.archive
    current_workout, controls = st.columns([4, 1], vertical_alignment="center")
    current_workout.text(f"Active workout: {state.get('archive_name', 'MetaMotion ZIP')}")
    controls.button("Clear workout", on_click=clear_workout)
    if not archive.recordings:
        st.warning("No reviewable pairs found.")
        if archive.issues:
            with st.expander(f"Import issues ({len(archive.issues)})"):
                st.table([{"Recording": i.recording_key, "Reason": i.reason} for i in archive.issues])
        return
    records = {r.recording_key: r for r in archive.recordings}
    labels = state.imported_labels
    counts = state.setdefault("imported_reps", {})
    edits = state.setdefault("imported_edits", {})
    if not st.session_state.get("recording_analysis"):
        st.session_state.recording_analysis = {
            k: describe_recording(r, peak_times=True) for k, r in records.items()
        }
    analysis = st.session_state.recording_analysis
    summaries = {k: (features, len(peaks) or None) for k, (features, peaks) in analysis.items()}
    days = {recording_day(r) for r in records.values()}
    day_slot, set_slot = st.columns(2)
    day = day_slot.selectbox("Workout day (UTC)", sorted(days, reverse=True), key=f"day-{digest}")
    sets = sorted((k for k, r in records.items() if recording_day(r) == day),
                  key=lambda k: records[k].accelerometer.epoch_ms[0])
    remaining = [k for k in sets if k not in labels]
    numbers = {k: n for n, k in enumerate(sets, 1)}
    chooser = f"set-{digest}-{day}"
    chat_context = (digest, day)
    if state.get("motion_chat_context") != chat_context:
        state.update(motion_chat_context=chat_context, motion_chat=[])
        for field in ("motion_last_seek", "motion_seek_pending", "motion_player_seek"):
            state.pop(field, None)
    pending_seek = state.pop("motion_seek_pending", None)
    if pending_seek:
        state[chooser] = pending_seek["recording"]
        state.motion_player_seek = pending_seek
    if chooser not in st.session_state:
        st.session_state[chooser] = remaining[0] if remaining else sets[0]
    key = set_slot.selectbox("Set", sets, key=chooser,
                             format_func=lambda k: f"Set {numbers[k]} · {'Saved' if k in labels else 'To review'}")
    st.caption(f"{len(sets) - len(remaining)} of {len(sets)} sets saved for this day")
    review_panel = st.container()
    day_log = st.container()
    with st.expander("Reference library for another workout"):
        st.caption("Download confirmed motion summaries and reload them with your next ZIP. No raw traces or filenames are included.")
        library_file = st.file_uploader("Load motion library", type="json",
                                        key=f"motion-library-{state.get('library_upload_version', 0)}")
        if library_file is not None:
            library_digest = sha256(library_file.getbuffer()).hexdigest()
            if library_digest != state.get("motion_library_id"):
                try:
                    library = parse_library(json.loads(library_file.getvalue()))
                except (TypeError, ValueError, OverflowError) as exc:
                    st.error(f"Cannot use this library: {exc}")
                else:
                    state.update(motion_library_id=library_digest, imported_library=library, imported_matches={})
        library = state.get("imported_library", ())
        if "motion_library_id" in state:
            def clear_library():
                state.pop("motion_library_id", None)
                state.pop("imported_library", None)
                state.imported_matches = {}
                state.library_upload_version = state.get("library_upload_version", 0) + 1

            st.button("Clear motion library", on_click=clear_library)
        examples = {tuple(f): name for f, name in library}
        for k, name in labels.items():
            if summaries[k][0] is not None:
                examples[tuple(summaries[k][0])] = name
        if examples:
            payload = {"format": "iaais-motion-v1", "examples": [
                {"features": list(f), "exercise": name} for f, name in examples.items()]}
            st.download_button("Download motion library", json.dumps(payload), "motion-library.json", "application/json")

    with st.expander("Filename-blind scorecard"):
        st.caption("Predict each recording from other UTC days. With only one day, hold out one recording instead. "
                   "Compare with filename hints, not independently verified exercise labels. Saved libraries and review edits are excluded.")
        if st.button("Run blind test"):
            st.session_state.blind_result = digest, blind_scorecard(records, summaries)
        result = st.session_state.get("blind_result")
        if result and result[0] == digest:
            scored = pd.DataFrame(result[1])
            totals = Counter(scored["Result"])
            st.write(" · ".join(f"{name}: {totals[name]}" for name in ("Correct", "Wrong", "Unknown", "Unscored")))
            st.write("Split: " + ("whole UTC days" if len(days) > 1 else "single recording"))
            st.caption("Filename-only baseline: a hint is available for "
                       f"{len(scored) - totals['Unscored']} of {len(scored)} recordings. Comparing a filename "
                       "with itself is not an independent accuracy test.")
            st.dataframe(pd.crosstab(scored["Filename hint"], scored["Result"]), hide_index=False)
            mismatches = scored.loc[scored["Result"] == "Wrong", ["Recording", "Filename hint", "Motion prediction"]]
            if not mismatches.empty:
                st.write("Disagreements to review")
                st.dataframe(mismatches, hide_index=True)
            st.download_button("Download scorecard", scored.to_csv(index=False), "blind-scorecard.csv", "text/csv")
        truth = st.file_uploader("Optional independent rep counts (CSV: Recording,Reps)", type="csv",
                                 key=f"rep-truth-{digest}")
        if truth:
            try:
                frame = pd.read_csv(truth, usecols=["Recording", "Reps"]).dropna(subset=["Reps"])
                if frame.Recording.duplicated().any() or not frame.Recording.isin(records).all():
                    raise ValueError("Use each recording key once and only keys from this ZIP.")
                actual = pd.to_numeric(frame.Reps, errors="raise")
                if not ((actual >= 0) & (actual % 1 == 0)).all():
                    raise ValueError("Rep counts must be nonnegative whole numbers.")
                error = (frame.Recording.map({k: v[1] for k, v in summaries.items()}) - actual).abs()
                st.write(f"Of {len(actual)} known counts: {(error == 0).sum()} exact · "
                         f"{(error <= 1).sum()} within one · {error.isna().sum()} without an estimate.")
            except (ValueError, TypeError) as exc:
                st.error(f"Cannot score rep counts: {exc}")

    matches = state.setdefault("imported_matches", {})

    def set_evidence(set_key):
        record = records[set_key]
        if set_key not in matches:
            matches[set_key] = exercise_match(set_key, records, summaries, labels, library)
        match = matches[set_key]
        _, peaks = analysis[set_key]
        if set_key in labels:
            exercise, source = labels[set_key], "saved"
        elif match:
            exercise, source = match, "motion"
        elif record.exercise_hint:
            exercise, source = record.exercise_hint, "filename"
        else:
            exercise, source = None, "unknown"
        return dict(set_number=numbers[set_key], exercise=exercise, source=source,
                    match=match, duration=record.duration_s, peaks=peaks, saved_reps=counts.get(set_key))

    evidence = set_evidence(key)
    record = records[key]
    player_seek = state.get("motion_player_seek")
    if player_seek and player_seek["recording"] != key:
        state.pop("motion_player_seek", None)
        player_seek = None
    messages = state.motion_chat
    with review_panel:
        if not remaining:
            st.success("All sets are saved. You can still edit a set or download the day’s log.")
        st.subheader("Motion playback")
        exercise = evidence["exercise"]
        source = evidence["source"]
        st.text({
            "saved": f"Saved exercise: {exercise}",
            "motion": f"Suggested exercise: {exercise}",
            "filename": f"Filename hint: {exercise}",
            "unknown": "Exercise unknown",
        }[source])
        st.caption({
            "saved": "This is the exercise you saved for the set.",
            "motion": "Its wrist acceleration and rotation resemble other recordings labeled with this exercise.",
            "filename": "The motion match was inconclusive. Check the filename hint before saving.",
            "unknown": "The motion match was inconclusive. You can still replay the sensor signals.",
        }[source])
        show_motion_playback(record, evidence["peaks"], exercise, player_seek["payload"] if player_seek else None)

        with st.expander("Workout assistant", expanded=True):
            if evidence["peaks"]:
                example_rep = min(3, len(evidence["peaks"]))
                st.caption(f"Ask about the motion, or try “Show me rep {example_rep}” and “Show me that again.”")
            else:
                st.caption("Ask why this exercise was suggested. Rep jumps are available on sets with estimated markers.")
            compare_key = None
            if len(sets) > 1:
                compare_key = st.selectbox(
                    "Compare with", [None, *(k for k in sets if k != key)],
                    format_func=lambda k: "This set only" if k is None else f"Set {numbers[k]}",
                    key=f"compare-{digest}-{key}",
                )
            comparison = set_evidence(compare_key) if compare_key else None
            question_scope = (key, compare_key, evidence, comparison)
            chat_history = st.container()
            explain_slot, reps_slot = st.columns(2)
            explain = explain_slot.button("Compare these sets" if comparison else "Explain this set")
            show_reps = reps_slot.button("Show rep times")
            typed = st.chat_input("Ask about the exercise, reps, or playback", max_chars=200,
                                  key=f"motion-question-{digest}-{day}")
            if explain or show_reps or typed:
                prompt = "Compare the exercise hints." if comparison else "What exercise is suggested and why?"
                question = (typed or ("Show rep times." if show_reps else prompt)).strip()
                if question:
                    with st.spinner("Checking your workout…"):
                        command = resolve_playback_command(
                            question, current_set=numbers[key],
                            sets={number: analysis[recording][1] for recording, number in numbers.items()},
                            last_seek=state.get("motion_last_seek"), generator_factory=local_generator,
                        ) if typed else None
                        if command:
                            answer, status = command.text, f"player_{command.source}"
                        else:
                            previous = messages[-1][0] if messages and messages[-1][3] == question_scope else None
                            answer, status, _ = explain_upload(
                                question, evidence, comparison, None,
                                generator_factory=local_generator, previous_question=previous,
                            )
                    messages.append((question, answer, status, question_scope))
                    del messages[:-4]
                    if command and command.set_number is not None and command.rep_number is not None:
                        destination = sets[command.set_number - 1]
                        peaks = analysis[destination][1]
                        index = command.rep_number - 1
                        peak = float(peaks[index])
                        state.motion_seek_count = state.get("motion_seek_count", 0) + 1
                        seek = {"time": peak, "play": command.replay, "id": state.motion_seek_count}
                        if command.replay:
                            start = float(peaks[index - 1]) if index else 0.0
                            end = float(peaks[index + 1]) if index + 1 < len(peaks) else records[destination].duration_s
                            seek.update(time=(start + peak) / 2 if index else start,
                                        end=(end + peak) / 2 if index + 1 < len(peaks) else end)
                        state.motion_last_seek = (command.set_number, command.rep_number)
                        state.motion_seek_pending = {"recording": destination, "payload": seek}
                        st.rerun()
            with chat_history:
                for question, answer, status, _ in messages:
                    with st.chat_message("user"):
                        st.text(question)
                    with st.chat_message("assistant"):
                        st.write(answer)
                        source_note = {
                            "model_explanation": "SmolLM2 explained the set evidence.",
                            "playback_evidence": "From the playback markers and saved review.",
                            "label_evidence": "From the set’s exercise label source.",
                            "player_model": "SmolLM2 interpreted the request. The player used the recording’s marker.",
                            "player_evidence": "The player used the recording’s marker.",
                            "player_clarification": "",
                        }.get(status, "Set evidence summary")
                        if source_note:
                            st.caption(source_note)

        estimate = summaries[key][1]
        st.subheader("Check and save")
        left, right = st.columns([2, 1])
        exercise_widget = f"exercise-{digest}-{key}"
        reps_widget = f"reps-{digest}-{key}"
        draft = edits.get(key, {})
        state[exercise_widget] = draft.get("exercise", exercise or "")
        state[reps_widget] = draft.get("reps", counts.get(key, estimate))

        def remember_edit(field, widget):
            edits.setdefault(key, {})[field] = state[widget]

        label = left.text_input("Exercise", key=exercise_widget, on_change=remember_edit,
                                args=("exercise", exercise_widget)).strip()
        reps = right.number_input("Reps", min_value=0, step=1, key=reps_widget,
                                  on_change=remember_edit, args=("reps", reps_widget))
        if key not in labels:
            st.caption("Check the estimated reps before saving." if estimate else
                       "Leave reps blank if you’re unsure.")

        def save_set():
            if labels.get(key) != label:
                state.imported_matches = {}
            labels[key] = label
            counts[key] = reps
            edits.pop(key, None)
            next_set = next((k for k in sets if k not in labels), None)
            if next_set is not None:
                st.session_state[chooser] = next_set

        other_sets_pending = any(k != key for k in remaining)
        action = "Save & next" if other_sets_pending else "Save set"
        st.button(action, type="primary", on_click=save_set,
                  disabled=not label or (not other_sets_pending and labels.get(key) == label and counts.get(key) == reps))
    with day_log:
        st.subheader("Day log")
        rows = [{"Set": numbers[k], "Exercise": set_evidence(k)["exercise"] or "Unknown",
                 "Reps": counts.get(k, summaries[k][1]), "Status": "Saved" if k in labels else "Draft"} for k in sets]
        st.dataframe(rows, hide_index=True)
        saved = [dict(row, Recording=k) for row, k in zip(rows, sets) if k in labels]
        if saved:
            st.download_button("Download saved sets for this day", pd.DataFrame(saved).to_csv(index=False),
                               f"workout-{day}.csv", "text/csv")
    with st.expander("How this set was analyzed"):
        st.text(key)
        st.write(
            f"**Sensor import.** {record.duration_s:.1f} seconds of shared recording time. "
            f"Acceleration: {record.accelerometer.measured_rate_hz:.1f} Hz. "
            f"Rotation: {record.gyroscope.measured_rate_hz:.1f} Hz."
        )
        st.write("**Exercise label.** " + {
            "motion": "Matched the wrist acceleration and rotation to similar labeled recordings.",
            "filename": "Used the filename hint after the motion match was inconclusive.",
            "saved": "Used the exercise label you saved.",
            "unknown": "Left the exercise unknown after the motion match was inconclusive.",
        }[evidence["source"]])
        peaks = evidence["peaks"]
        if peaks:
            st.write(f"**Rep estimate.** Found {len(peaks)} regularly spaced peaks on one wrist sensor axis.")
            st.caption("Peak times (seconds): " + ", ".join(f"{t:.1f}" for t in peaks))
        else:
            st.write("**Rep estimate.** No reliable peaks found.")
        if st.toggle("Show raw sensor axes"):
            origin = max(record.accelerometer.epoch_ms[0], record.gyroscope.epoch_ms[0])
            for panel, stream in zip(st.columns(2), (record.accelerometer, record.gyroscope)):
                with panel:
                    seconds = (stream.epoch_ms - origin) / 1000
                    overlap = (seconds >= 0) & (seconds <= record.duration_s)
                    stride = max(1, (int(overlap.sum()) + 1999) // 2000)
                    trace(f"{stream.kind} ({stream.unit})", seconds[overlap][::stride], stream.values[overlap][::stride])
    if archive.issues:
        with st.expander(f"Import issues ({len(archive.issues)})"):
            st.table([{"Recording": i.recording_key, "Reason": i.reason} for i in archive.issues])
    if labels:
        rows = [{"Recording": k, "Duration (s)": round(records[k].duration_s, 3), "Exercise": labels[k], "Reps": counts.get(k)}
                for k in records if k in labels]
        log = pd.DataFrame(rows)
        with st.expander("Export all workout days"):
            st.download_button("Download all saved sets", log.to_csv(index=False), "workout-log.csv", "text/csv")


def show_wrist_comparison():
    report_path = ROOT / "artifacts/capstone/wrist_comparison.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.info("The saved wrist comparison report is unavailable in this checkout.")
        return
    st.caption(f"Saved wrist experiment · {report['recordings']} recordings · {report['days']} UTC days")
    methods = report["methods"]
    st.subheader("Naming exercises on a held-out day")
    totals = {name: pd.DataFrame(data["outcomes"]).sum(axis=1) for name, data in methods.items()}
    st.table(pd.DataFrame(totals).loc[["Correct", "Wrong", "Unknown"]])
    st.caption("Each prediction excluded the entire target day. Correct means agreement with the filename.")
    st.subheader("Grouping recordings without exercise names")
    method = st.radio("Compare motion groups", ["Original features", "With timing and rotation"], horizontal=True)
    model = "Temporal" if method == "With timing and rotation" else "Baseline"
    groups = pd.DataFrame.from_dict(methods[model]["groups"], orient="index")
    groups.index = ["Group " + str(i) for i in groups.index]
    st.table(groups.rename(columns={"dead": "Deadlift", "ohp": "Overhead press", "bench": "Bench",
                                    "squat": "Squat", "row": "Row"}))
    st.caption("Groups were formed from motion alone. Filenames were revealed afterward.")


def show_walkthrough_signal(session, window):
    signal = session.windows[window].signal[:, 0]
    payload = json.dumps({"seconds": TIMES.tolist(), "values": signal.tolist()}, allow_nan=False)
    template = (ROOT / "src/iaais/capstone/walkthrough_signal.html").read_text(encoding="utf-8")
    document = template.replace("__SIGNAL_DATA__", payload)
    if hasattr(st, "iframe"):
        st.iframe(document)
    else:
        html(document, height=190, scrolling=True)


def show_module_walkthrough(session):
    state = st.session_state
    window_picker, run_control = st.columns([2, 1], vertical_alignment="bottom")
    window = window_picker.selectbox("Synthetic workout window", list(session.windows),
                                     index=1, key="walkthrough_window")
    run = run_control.button("Run module walkthrough", type="primary")
    progress = st.empty()
    snapshot = state.get("module_walkthrough")
    if not isinstance(snapshot, dict) or snapshot["result"][:2] != (session.revision, window):
        snapshot = None

    if run:
        statuses = {}
        state.pop("module_walkthrough", None)

        def report(modules, status, _elapsed_ms, _detail):
            for module in modules:
                statuses[module] = status
            progress.html(run_progress_html(window, statuses, modules))

        try:
            result = run_walkthrough(session, window, report)
        except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
            progress.html(run_progress_html(window, statuses, error=str(exc)))
            return
        snapshot = {"result": result, "story": walkthrough_story(session, window), "statuses": statuses}
        state.module_walkthrough = snapshot
        state.walkthrough_step = STEPS[0]
        progress.empty()

    if snapshot is None:
        progress.html(journal_card(window, "Follow one set",
                                   "Run the walkthrough to see how a recording becomes a suggestion, a review note, and a saved exercise."))
        return

    revision, _, rows, reply, image_ran = snapshot["result"]
    story = snapshot["story"]
    statuses = snapshot["statuses"]
    original_revision = snapshot.get("original_revision", revision)
    state.setdefault("walkthrough_step", STEPS[0])
    step = st.segmented_control("Review step", STEPS, key="walkthrough_step") or STEPS[0]
    if step == "Recording":
        st.html(journal_card(window, "Start with the movement",
                             "This four-second synthetic recording is the window we’re reviewing."))
        show_walkthrough_signal(session, window)
    elif step == "Exercise suggestion":
        st.html(suggestion_html(window, story))
    elif step == "Review note":
        st.html(review_html(window, story))
    elif step == "Review queue":
        st.html(queue_html(window, story))
        current = story.confirmed_exercise or story.suggested_exercise
        if current:
            label = st.selectbox("Exercise to confirm", LABELS, index=LABELS.index(current),
                                 format_func=exercise_label, key=f"walk-label-{window}-{revision}")

            def confirm_label():
                if not session.confirm_review(window, label, revision):
                    return
                plan = session.review_plan()
                latest = walkthrough_story(session, window)
                revised_rows = refresh_review_rows(session, window, rows, plan)
                revised = replace(
                    story, review_order=latest.review_order, confirmed_exercise=latest.confirmed_exercise,
                    summary=f"{exercise_label(story.suggested_exercise)} was the leading suggestion. {latest.summary}",
                )
                revised_statuses = {**statuses, "Knowledge Base": "updated",
                                    "Planner": "updated", "Search Engine": "updated"}
                state.module_walkthrough = {
                    "result": (session.revision, window, revised_rows, reply, image_ran),
                    "story": revised, "statuses": revised_statuses, "original_revision": original_revision,
                }

            st.button("Confirm and update queue", type="primary", on_click=confirm_label,
                      disabled=label == story.confirmed_exercise)
    else:
        st.html(explanation_html(window, story))
        with st.expander("See the assistant’s reply"):
            if revision != original_revision:
                st.caption("This reply was captured before you confirmed the exercise.")
            st.write(reply.text)

    index = STEPS.index(step)
    back, advance = st.columns(2)
    if index:
        back.button(f"Back: {STEPS[index - 1]}", on_click=state.update,
                    kwargs={"walkthrough_step": STEPS[index - 1]})
    if index + 1 < len(STEPS):
        advance.button(f"Next: {STEPS[index + 1]}", on_click=state.update,
                       kwargs={"walkthrough_step": STEPS[index + 1]})

    with st.expander("What did the app do here?"):
        for row in rows:
            module = row["Module"]
            if module in STAGE_MODULES[step]:
                st.markdown(f"**{module}**")
                st.caption(row["Role"])
                st.write(row["Observed output"])
                status = statuses.get(module)
                if status and status != "complete":
                    st.caption(STATUS_LABELS[status])

    if st.toggle("Show the extra signal and image checks", key="walkthrough_diagnostics"):
        outputs = {row["Module"]: row["Observed output"] for row in rows}
        signal_panel, image_panel = st.columns(2)
        with signal_panel:
            st.subheader("Another look at the signal")
            show_walkthrough_signal(session, window)
            st.write(outputs["Neural Perception"])
            st.caption("Neural Perception uses the same recording for a separate check.")
        with image_panel:
            st.subheader("A sample pose")
            if image_ran:
                st.image(session.image_preview(window), width=172, caption="Synthetic pose")
            st.write(outputs["Vision"])
            st.caption("Vision checks a separate sample image.")


comparison_link = "comparison" in st.query_params
linked_view = st.query_params.get("view")
instructor_link = comparison_link or linked_view == "confidence"
with st.sidebar:
    st.html('<div class="iaais-brand"><span class="iaais-brand-mark" aria-hidden="true">'
            '<i></i><i></i><i></i></span>IAAIS</div>')
    views = ["Workout review", "Import recording", "System monitor"]
    initial_view = "System monitor" if instructor_link or linked_view == "modules" else "Import recording"
    view = st.radio("Workspace", views, index=views.index(initial_view))
if view == "Import recording":
    imported_workout()
    st.stop()

if view == "System monitor":
    st.title("System monitor")
    sections = ["Module walkthrough", "Uploaded workouts", "Raw telemetry", "Instructor tools"]
    section = st.radio("Monitor view", sections, index=3 if instructor_link else 0, horizontal=True)
    if section == "Uploaded workouts":
        st.write("Uploaded workouts use each recording’s native timestamps and a reference matcher. "
                 "The synthetic classifier and vision models were developed on course fixtures.")
        st.table(upload_module_rows())
        st.caption("To inspect a specific upload, open **How this set was analyzed** below the day log.")
        st.stop()
    if section == "Instructor tools":
        tool = st.radio("Teaching tool", ["Explore exercise confidence", "Wrist model comparison"],
                        index=1 if comparison_link else 0, horizontal=True)
        if tool == "Explore exercise confidence":
            explore_evidence()
        else:
            show_wrist_comparison()
        st.stop()

if not isinstance(st.session_state.get("workout"), WorkoutSession):
    st.session_state.workout = WorkoutSession(local_generator())
    st.session_state.messages = []
session = st.session_state.workout
with st.sidebar:
    if view == "Workout review":
        role = st.radio("Response detail", ["Client", "Coach"])
    if st.button("Reset demo session"):
        for name in list(st.session_state):
            if name in {"workout", "demo_window", "shap_view", "module_walkthrough"} or name.startswith("demo_label_"):
                del st.session_state[name]
        st.rerun()

if view == "Workout review":
    st.title("Workout review")
    st.caption(f"Synthetic demo · {len(session.confirmed)} of {len(session.windows)} windows confirmed")
    review_panel = st.container()
    with st.expander("Ask about the demo"):
        examples = ["Classify W01 and explain uncertainty and plan review for DEMO",
                    "Find unusual windows in DEMO", "Inspect the image for W02"]
        query = st.selectbox("Example request", examples, label_visibility="collapsed")
        example = st.button("Run example", type="primary")
        typed = st.chat_input("Ask about W01, W02 or W03", max_chars=350)
        if typed or example:
            user_message = typed or query
            start = perf_counter()
            with st.spinner("Checking the workout record..."):
                reply = session.ask(user_message, role)
            session.events.append({"turn": session.turn, "module": "Turn total",
                                   "ms": round((perf_counter() - start) * 1000, 2),
                                   "status": reply.status})
            st.session_state.messages.append((user_message, reply))
        for message, reply in st.session_state.messages[-8:]:
            with st.chat_message("user"):
                st.text(message)
            with st.chat_message("assistant"):
                st.write(reply.text)
                if reply.status == "model_explanation":
                    st.caption("Generated for this question by local SmolLM2. Check the explanation against the workout evidence.")
                elif reply.status.startswith("template_"):
                    st.caption("Workout evidence · " + {
                        "template_model_unavailable": "local model unavailable",
                        "template_model_error": "local generation failed",
                        "template_candidate_rejected": "the model reply failed evidence checks",
                    }[reply.status])
        if (typed or example) and session.selection:
            st.session_state.demo_window = session.selection
        pending = session.pending
        if pending and pending.window == st.session_state.get("demo_window") and st.button(f"Confirm {pending.label} for {pending.window}"):
            if session.confirm(pending):
                st.rerun()
    with review_panel:
        plan = session.review_plan()
        if plan is None:
            st.caption("All demo windows are reviewed.")
        elif plan.success:
            queue = [action.name.removeprefix("review ") for action in plan.actions]
            st.write("**Review queue**  " + " → ".join(queue))
            if queue:
                st.button("Open next in queue", on_click=st.session_state.update,
                          kwargs={"demo_window": queue[0]})
        else:
            st.warning("The planner couldn’t build a review queue.")
        window = st.selectbox("Window", list(session.windows), key="demo_window")
        session.selection = window
        row = session.windows[window]
        pred, _, _, review, decision = session.analyze_window(window)
        st.subheader(f"{window} · {session.confirmed.get(window, 'Awaiting review')}")
        st.write(f"Suggested: {pred.label} ({pred.confidence:.1%})")
        if review.reasons:
            st.caption("Review reason: " + ", ".join(reason.replace("_", " ") for reason in review.reasons))
        accel, gyro = st.columns(2)
        with accel:
            trace("Acceleration (m/s²)", TIMES, row.signal[:, :3])
        with gyro:
            trace("Angular velocity (rad/s)", TIMES, row.signal[:, 3:])
        current = session.confirmed.get(window, pred.label)
        label = st.selectbox("Exercise label", LABELS, index=LABELS.index(current),
                             key=f"demo_label_{window}_{session.revision}")
        st.button("Confirm label", type="primary", disabled=session.confirmed.get(window) == label,
                  on_click=session.confirm_review, args=(window, label, session.revision))
        if session.confirmed:
            st.table([{"Window": w, "Confirmed exercise": exercise} for w, exercise in session.confirmed.items()])
        if st.button("Explain prediction"):
            baseline, raw, weights = tree_shap(row.features, pred.label)
            st.session_state.shap_view = window, baseline, raw, weights[:6]
        if "shap_view" in st.session_state and st.session_state.shap_view[0] == window:
            _, baseline, raw, weights = st.session_state.shap_view
            st.bar_chart(pd.DataFrame(weights, columns=["Feature", "SHAP contribution"]),
                         x="Feature", y="SHAP contribution", horizontal=True, height=245)
            st.caption(f"Raw score {raw:.3f}, reference {baseline:.3f}. Decision: {decision.action}.")
else:
    if section == "Module walkthrough":
        show_module_walkthrough(session)
    else:
        a, b, c = st.columns(3)
        a.metric("Recorded events", len(session.events))
        b.metric("Session revision", session.revision)
        c.metric("Language model", "Local" if session.generator else "Template")
        st.subheader("Module telemetry")
        st.dataframe(pd.DataFrame(reversed(session.events)), width="stretch", hide_index=True)
        report = ROOT / "artifacts" / "capstone" / "audit.json"
        if report.exists():
            audit = json.loads(report.read_text())
            st.subheader("Synthetic holdout audit")
            st.dataframe(pd.DataFrame(audit["groups"]), width="stretch", hide_index=True)
            checks = audit.get("red_team", [])
            if checks:
                st.caption(f"Boundary checks passed: {sum(check['pass'] for check in checks)} of {len(checks)}")
            st.caption("Decision values describe offline shadow staging on synthetic recordings.")
