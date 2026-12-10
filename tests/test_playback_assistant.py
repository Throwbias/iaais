from types import SimpleNamespace

import pytest

from iaais.capstone.playback_assistant import resolve_playback_command


SETS = {1: (0.4, 2.4, 4.4), 2: (0.5, 2.6, 4.8), 3: ()}


@pytest.mark.parametrize(("question", "set_number", "rep", "seconds", "replay"), [
    ("Show the third rep in Set 2.", 2, 3, 4.8, False),
    ("Play Set 2 rep 3.", 2, 3, 4.8, True),
    ("Jump to rep 2 set 1.", 1, 2, 2.4, False),
    ("Open rep two in the second set.", 2, 2, 2.6, False),
    ("Can you take me to the last rep?", 1, 3, 4.4, False),
])
def test_resolves_playback_commands_from_marker_evidence(question, set_number, rep, seconds, replay):
    reply = resolve_playback_command(question, current_set=1, sets=SETS)
    assert (reply.set_number, reply.rep_number, reply.seconds) == (set_number, rep, seconds)
    assert reply.replay is replay
    assert reply.source == "evidence"


def test_model_can_choose_to_play_the_validated_rep_for_flexible_wording():
    def generate(system, choices, *, max_new_tokens):
        assert "Action 1: Jump to and pause at rep 3 in Set 2." in choices
        assert "Action 2: Play rep 3 in Set 2." in choices
        return "2"

    reply = resolve_playback_command(
        "Show me rep 3 in Set 2", current_set=1, sets=SETS,
        generator_factory=lambda: SimpleNamespace(generate=generate),
    )
    assert (reply.set_number, reply.rep_number, reply.seconds) == (2, 3, 4.8)
    assert reply.replay
    assert reply.source == "model"


def test_model_cannot_supply_new_target_or_timestamp():
    generator = SimpleNamespace(generate=lambda *args, **kwargs: "Set 3, rep 1, 99 seconds")
    reply = resolve_playback_command(
        "Jump to rep 3 in Set 2", current_set=1, sets=SETS, generator_factory=lambda: generator,
    )
    assert (reply.set_number, reply.rep_number, reply.seconds) == (2, 3, 4.8)
    assert not reply.replay
    assert reply.source == "evidence"


def test_explicit_request_can_fall_back_when_model_prefers_clarification():
    generator = SimpleNamespace(generate=lambda *args, **kwargs: "2")
    reply = resolve_playback_command(
        "Jump to rep 3 in Set 2", current_set=1, sets=SETS, generator_factory=lambda: generator,
    )
    assert (reply.set_number, reply.rep_number, reply.seconds) == (2, 3, 4.8)
    assert reply.source == "evidence"


def test_replay_and_next_can_use_last_assistant_jump():
    last_seek = (2, 2)
    replay = resolve_playback_command("Show me that again.", current_set=1, sets=SETS, last_seek=last_seek)
    assert (replay.set_number, replay.rep_number, replay.seconds, replay.replay) == (2, 2, 2.6, True)
    jump = resolve_playback_command("Show the next rep.", current_set=2, sets=SETS, last_seek=last_seek)
    assert (jump.set_number, jump.rep_number, jump.seconds) == (2, 3, 4.8)


@pytest.mark.parametrize(("question", "fragment"), [
    ("Show me that again.", "Which rep should I show?"),
    ("Jump to rep 2 in Set 4.", "Set 4 is unavailable"),
    ("Show rep 2 in Set 3.", "no estimated rep markers"),
    ("Show rep 9 in Set 2.", "3 estimated rep markers"),
    ("Show rep 1 or 2.", "Tell me one set and rep"),
])
def test_clarification_leaves_playhead_unchanged(question, fragment):
    reply = resolve_playback_command(question, current_set=1, sets=SETS)
    assert reply.source == "clarification"
    assert reply.seconds is None
    assert fragment in reply.text


@pytest.mark.parametrize("question", [
    "Show rep times.",
    "What time did rep 3 start?",
    "How consistent were the reps?",
    "Explain that again.",
    "Don't play rep 3.",
])
def test_information_or_negative_commands_have_no_playback_action(question):
    assert resolve_playback_command(question, current_set=1, sets=SETS, last_seek=(2, 2)) is None
