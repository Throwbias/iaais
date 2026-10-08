"""Participant-separated train, tuning, calibration, and test partitions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .models import TrainingExample


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    training: tuple[TrainingExample, ...]
    validation: tuple[TrainingExample, ...]
    calibration: tuple[TrainingExample, ...]
    test: tuple[TrainingExample, ...]


def participant_split(
    examples: Iterable[TrainingExample], *, random_state: int = 0
) -> DatasetSplit:
    """Approximately 60/10/10/20 by participant, never by overlapping windows.

    The two 10% partitions together form the milestone's 20% validation set.
    One tunes the forest; the other fits temperature scaling. At least ten
    participants and every outcome in every partition are required. Collect
    more recordings instead of repeatedly choosing favorable split seeds.
    """

    rows = tuple(examples)
    if not rows or any(not isinstance(row, TrainingExample) for row in rows):
        raise ValueError("Supply labeled TrainingExample instances")
    if any(row.participant_id is None or row.group_id is None for row in rows):
        raise ValueError(
            "participant_id and recording group_id are required for splitting"
        )
    recording_owners: dict[str, str] = {}
    for row in rows:
        if (
            row.group_id in recording_owners
            and recording_owners[row.group_id] != row.participant_id
        ):
            raise ValueError(
                "A recording group_id cannot belong to multiple participants"
            )
        recording_owners[row.group_id] = row.participant_id
    participants = sorted({row.participant_id for row in rows})
    if len(participants) < 10:
        raise ValueError(
            "At least ten participants are required for four separate partitions"
        )
    np.random.default_rng(random_state).shuffle(participants)
    count = len(participants)
    cut1, cut2, cut3 = int(count * 0.6), int(count * 0.7), int(count * 0.8)
    groups = [
        set(participants[:cut1]),
        set(participants[cut1:cut2]),
        set(participants[cut2:cut3]),
        set(participants[cut3:]),
    ]
    partitions = [
        tuple(row for row in rows if row.participant_id in group) for group in groups
    ]
    labels = {row.label for row in rows}
    if any({row.label for row in partition} != labels for partition in partitions):
        raise ValueError(
            "Each partition must cover every supported class; collect more labeled data"
        )
    return DatasetSplit(*partitions)
