from types import SimpleNamespace

import pytest

from iaais.capstone.upload_explanation import explain_upload


def test_upload_comparison_shows_sources_and_unknown_rep_estimate():
    first = dict(set_number=1, exercise="bench", source="motion", match="bench",
                 duration=8.0, peaks=(1.0, 3.1, 5.2, 7.3))
    second = dict(set_number=2, exercise="squat", source="filename", match=None,
                  duration=7.6, peaks=())

    def generate(system, user, *, max_new_tokens):
        assert "Set 1: bench press from similar wrist recordings." in user
        assert "4 estimated rep peaks" in user
        assert "Set 2: squat from its filename." in user
        assert "The rep count is unknown." in user
        assert "Review priority and exercise technique are unknown." in user
        return "The first set has a motion match. The second set has a filename hint."

    text, status, sources = explain_upload("How do those sets compare?", first, second,
                                          SimpleNamespace(generate=generate))
    assert status == "model_explanation"
    assert sources == ("SET-1", "SET-2")
    assert "Workout evidence" in text


def test_upload_explanation_keeps_custom_labels_out_of_the_model_prompt():
    recording = dict(set_number=1, exercise="a private label", source="saved",
                     match="a custom reference", duration=4.0, peaks=())

    def generate(system, user, *, max_new_tokens):
        assert "a private label" not in user
        assert "a custom reference" not in user
        assert "a label saved by you" in user
        assert "Previous question: What happened in Set 1 and how long did it last?" in user
        assert "Follow-up: What did that movement resemble?" in user
        return "The recording contained 97 reps."

    text, status, sources = explain_upload("What did that movement resemble?", recording, None,
                                          SimpleNamespace(generate=generate),
                                          previous_question="What happened in Set 1 and how long did it last?")
    assert status == "template_candidate_rejected"
    assert sources == ("SET-1",)
    assert "The rep count is unknown." in text


def test_label_question_passes_match_but_no_rep_counts():
    recording = dict(set_number=1, exercise="bench", source="motion", match="bench",
                     duration=4.0, peaks=(1.0, 3.0))

    def generate(system, user, *, max_new_tokens):
        assert "wrist motion is similar to recordings labeled bench press" in user
        assert "estimated rep peaks" not in user
        return "The motion resembles bench press.\n\nThe motion resembles bench press."

    text, status, _ = explain_upload("What exercise is suggested and why?", recording, None,
                                     SimpleNamespace(generate=generate))
    assert status == "model_explanation"
    assert text.count("The motion resembles bench press.") == 1


def test_filename_only_suggestion_reports_its_source_without_generation():
    recording = dict(set_number=1, exercise="bench", source="filename", match=None, peaks=())

    def load_model():
        raise AssertionError("A filename-only suggestion should report its source directly")

    result = explain_upload("What exercise is suggested and why?", recording, None, None,
                            generator_factory=load_model)
    assert result == (
        "Set 1: bench press from its filename. There is no clear match to a labeled reference. [SET-1]",
        "label_evidence", ("SET-1",),
    )


def test_general_question_loads_the_model_with_saved_and_estimated_rep_facts():
    recording = dict(set_number=1, exercise="squat", source="saved", match="squat",
                     duration=4.0, peaks=(1.0, 3.0), saved_reps=1)

    def generate(system, user, *, max_new_tokens):
        assert "You saved a rep count of 1." in user
        assert "The wrist signal showed 2 estimated rep peaks." in user
        return "You saved one rep after reviewing the recording."

    text, status, _ = explain_upload("Summarize this set.", recording, None, None,
                                     generator_factory=lambda: SimpleNamespace(generate=generate))
    assert status == "model_explanation"
    assert "You saved one rep after reviewing the recording." in text


@pytest.mark.parametrize(("question", "expected"), [
    ("When did rep 3 happen?", "Estimated rep 3 peaks at 4.2 seconds"),
    ("What time was the second rep?", "Estimated rep 2 peaks at 2.6 seconds"),
    ("When was the last repetition?", "Estimated rep 3 peaks at 4.2 seconds"),
    ("When did rep 4 happen?", "Estimated rep 4 has no marker"),
    ("Show rep times", "Estimated rep peaks occur at 0.8, 2.6, 4.2 seconds"),
    ("How many reps?", "You saved a rep count of 0. The wrist signal showed 3 estimated rep peaks."),
    ("how much time on average between each rep", "The average time between estimated rep peaks was 1.7 seconds."),
])
def test_rep_questions_use_playback_evidence_without_loading_model(question, expected):
    recording = dict(set_number=1, peaks=(0.8, 2.6, 4.2), saved_reps=0)

    def load_model():
        raise AssertionError("Exact playback answers should not load the model")

    text, status, sources = explain_upload(question, recording, None, None, generator_factory=load_model)
    assert status == "playback_evidence"
    assert sources == ("SET-1",)
    assert expected in text


@pytest.mark.parametrize(("peaks", "detected"), [((), "no estimated rep peaks"), ((1.2,), "one estimated rep peak")])
def test_average_rep_interval_requires_two_markers(peaks, detected):
    recording = dict(set_number=1, peaks=peaks, saved_reps=5)
    answer, status, sources = explain_upload("How much time on average between each rep?", recording, None, None)
    assert status == "playback_evidence"
    assert sources == ("SET-1",)
    assert detected in answer
    assert "At least two peaks are needed" in answer


def test_rep_timing_targets_the_selected_comparison_and_handles_missing_markers():
    first = dict(set_number=1, peaks=(0.8, 2.6, 4.2))
    second = dict(set_number=2, peaks=(), saved_reps=5)

    text, status, sources = explain_upload("When did rep 3 happen in Set 2?", first, second, None)
    assert sources == ("SET-2",)
    assert status == "playback_evidence"
    assert "The wrist signal had no estimated rep peaks to time." in text
    assert "4.2" not in text

    text, _, sources = explain_upload("How many reps were in Set 3?", first, second, None)
    assert not sources
    assert "Choose the requested set" in text


def test_rep_timing_follow_up_can_reference_the_prior_rep():
    first = dict(set_number=1, peaks=(0.8, 2.6, 4.2))
    second = dict(set_number=2, peaks=(1.3, 3.2, 4.7))
    text, status, sources = explain_upload("When did that happen?", first, second, None,
                                          previous_question="Tell me about rep 3 in Set 2.")
    assert status == "playback_evidence"
    assert sources == ("SET-2",)
    assert "4.7 seconds" in text
