"""Supervised prediction for the IAAIS exercise-recognition domain."""

from .classifier import Classifier
from .dataset import DatasetSplit, participant_split
from .features import (
    InertialFeatureEngineer,
    KnowledgeBaseFeatureExtractor,
    PreparedInertialWindow,
    prepare_inertial_window,
    write_sensor_features_to_knowledge_base,
)
from .models import (
    ClassifierEvaluation,
    ClassifierPrediction,
    DeploymentReport,
    FeatureContribution,
    FeatureFactSpec,
    FeatureVector,
    PredictionContext,
    TrainingExample,
)

__all__ = [
    "Classifier",
    "ClassifierEvaluation",
    "ClassifierPrediction",
    "DatasetSplit",
    "DeploymentReport",
    "FeatureContribution",
    "FeatureFactSpec",
    "FeatureVector",
    "InertialFeatureEngineer",
    "KnowledgeBaseFeatureExtractor",
    "PredictionContext",
    "PreparedInertialWindow",
    "TrainingExample",
    "participant_split",
    "prepare_inertial_window",
    "write_sensor_features_to_knowledge_base",
]
