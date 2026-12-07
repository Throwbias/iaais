"""Models for the public synthetic demonstration."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from iaais.classifier import Classifier, PredictionContext
from iaais.pattern_recognizer import PatternRecognizer, PatternWindow
from .demo_data import FEATURE_VERSION, LABELS, PROFILE, RATE, fixture
from .policy import choose_action, expert_review
from iaais.knowledge_base import KnowledgeBase


@dataclass(frozen=True)
class FixtureModels:
    classifier: Classifier
    pattern: PatternRecognizer


def context(row):
    return PredictionContext(sensor_profile=PROFILE, age=33,
                             quality_flags=("clipped",) if row.corrupted else (),
                             subgroups={"motion": row.cohort})


def pattern_input(row):
    return PatternWindow(row.id, row.features, row.participant, row.session, (0., 4.),
                         context=context(row), feature_version=FEATURE_VERSION,
                         reviewed_normal=not row.corrupted)


@lru_cache(maxsize=1)
def train_fixture():
    data = fixture()
    train, cal = data["train"], data["calibration"]
    forest = Classifier(supported_exercises=LABELS, supported_sensor_profiles=(PROFILE,),
                        n_estimators=96, max_depth=7, random_state=5350)
    forest.fit(r.training_example() for r in train)
    forest.calibrate(r.training_example() for r in cal)
    recognizer = PatternRecognizer(sensor_profile=PROFILE, n_estimators=80, random_state=5350)
    recognizer.fit(pattern_input(r) for r in train)
    recognizer.calibrate([pattern_input(r) for r in cal], target_false_flag_rate=.10)
    return FixtureModels(forest, recognizer)


def diagnose(row, models, *, draft_threshold=.80):
    prediction = models.classifier.predict(row.features, entity_id=row.id, context=context(row))
    anomaly = models.pattern.recognize(pattern_input(row))
    reasons = tuple(reason for reason in prediction.review_reasons
                    if reason not in ("deployment_not_validated", "below_draft_threshold"))
    if anomaly.anomaly_flag is True:
        reasons += ("unusual_sensor_window",)
    if anomaly.anomaly_flag is None:
        reasons += ("anomaly_score_unavailable",)
    eligible = prediction.confidence >= draft_threshold and not reasons
    return prediction, anomaly, reasons, eligible


def shadow_decision(row, models, *, draft_threshold=.80):
    pred, pattern, reasons, eligible = diagnose(row, models, draft_threshold=draft_threshold)
    review = expert_review(KnowledgeBase(), row.id, quality=reasons, eligible=eligible)
    decision = choose_action(review, confidence=pred.confidence,
                             anomaly=pattern.anomaly_flag is not False, verified=False,
                             sandbox=True)
    return pred, pattern, decision
