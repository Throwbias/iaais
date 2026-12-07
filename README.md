# Intelligent Adaptive AI System — IAAIS

IAAIS is a CSC5350 course project exploring an intelligent adaptive AI system. The current concept may use wearable gyroscope and accelerometer data to recognize exercises, estimate repetitions, log workouts, and support user review.

## Planned capabilities

- Symbolic reasoning and knowledge representation
- Search and planning methods
- Probabilistic reasoning over uncertain sensor and classifier evidence
- Machine learning for sensor-based exercise recognition
- Natural language processing for workout interaction and review
- Generative AI features for adaptive assistance
- A Streamlit interface for demonstrations and user review

## CSC5350 capstone release

The [v1.0 course demo](docs/capstone/README.md) brings the thirteen modules
together in a local Streamlit workout review and diagnostics app. Its
[System Card](docs/capstone/SYSTEM_CARD.md) documents the synthetic data, measured
disparities, and operating limits. The module notes below describe the earlier
implementation as it was developed.

## Implementation notes by chapter

The repository began as an environment scaffold. The implemented course
components currently reach Chapter 7: the Chapter 2 Search Engine in
`src/iaais/search_engine/`, the Chapter 3 Knowledge Base in
`src/iaais/knowledge_base/`, the Chapter 4 Planner in
`src/iaais/planner/`, the Chapter 5 Uncertainty Module in
`src/iaais/uncertainty/`, and the Chapter 6 Classifier in
`src/iaais/classifier/`, and the Chapter 7 Pattern Recognizer in
`src/iaais/pattern_recognizer/`.

The Search Engine exposes a uniform problem interface:

- `initial_state` — the starting state;
- `goal_test(state)` — whether a state satisfies the goal; and
- `actions(state)` — the transitions available from that state.

The default strategy is bounded A*. Uniform-cost, breadth-first, depth-first,
and greedy best-first search are also available. A* is the intended IAAIS
default because the exercise-interpretation state space should be finite and
bounded, with a small branching factor and useful domain estimates for the
remaining interpretation cost. The initial MVP design assumption is a
branching factor of roughly 2–4 candidate actions per state and a solution
depth of roughly 5–30 interpretation actions; the engine records expansion
and frontier statistics so those assumptions can be checked against real
sessions later. With an admissible heuristic, A* provides a least-cost
solution; without one, the result is explicitly not labeled as
optimality-guaranteed. The future Knowledge Base heuristic should be a lower
bound on the remaining interpretation cost—for example, the minimum cost of
covering each still-unexplained interval—so it does not overestimate the true
cost of completing the log.

The initial problem is not adversarial: there is no opponent choosing actions
against IAAIS and no competitive utility to maximize. Minimax and MCTS are
therefore outside this module. They would only become relevant if a later
IAAIS feature modeled an opposing agent or a stochastic game-like decision.

The engine is intentionally domain-neutral. It does not contain exercise
facts or Knowledge Base rules. Later modules can supply those through the
action function and heuristic, while the Planner can reuse the same interface
for action-sequence search.

Run the demonstration in `notebooks/01_search_engine.ipynb` after selecting
the `Python (IAAIS)` kernel. Behavioral tests are in
`tests/test_search_engine.py`.

### Knowledge Base — Chapter 3

The Knowledge Base uses a small Horn-style production-rule formalism. It
stores grounded facts with confidence, status, source, timestamps or
intervals, polarity, and provenance. Forward chaining derives reviewable
facts, while queries distinguish `ENTAILED`, `CONTRADICTED`, `CONFLICTED`, and
`UNKNOWN`.

The module uses an open-world assumption: missing evidence remains unknown.
Explicit negative facts are required to establish contradiction. Explanations
retain the supporting fact IDs and rule names in an indented explanation tree.
`KnowledgeBaseSearchAdapter` connects Knowledge Base evidence to the generic
Search Engine without moving domain rules into the search algorithm. It can
also supply `check_constraints`, `estimate_remaining_cost`, and
`record_search_result` callbacks for the later Planner integration.

Run `notebooks/02_knowledge_base.ipynb` for the facts, rules, open-world
queries, explanations, and cross-module search demonstration. Behavioral tests
are in `tests/test_knowledge_base.py` and
`tests/test_knowledge_base_search_adapter.py`.

### Planner — Chapter 4

The deterministic Planner reads a Knowledge Base snapshot into an immutable
symbolic state, applies grounded STRIPS-style actions, and calls the Search
Engine with a delete-relaxed lower-bound heuristic. Successful and
unsuccessful plan attempts are written back as proposed `plan_result` and
search-run facts. Planner bookkeeping is excluded from later world-state
snapshots so a plan does not accidentally plan from its own history.

Proposed evidence can support a provisional plan, but the result is marked for
review. Conflicting active positive and negative evidence blocks planning until
it is reviewed. `KnowledgeBase.retract_fact` rejects corrected evidence without
deleting its history and invalidates active conclusions derived from that
evidence. `Planner.replan` then generates a new plan from the corrected KB
state and records which earlier plan it replaces. Execution updates reported by
the future Decision Agent remain proposed; the Planner does not control a
person or device and does not silently overwrite confirmed evidence.

The current IAAIS domain is a finite interpretation workflow, so it uses the
deterministic path. `ValueIterationPlanner` is also available as a separate
generic component for future stochastic domains; it returns a policy rather
than pretending that one fixed sequence is valid under probabilistic
outcomes.

Run `notebooks/03_planner.ipynb` for both demonstrations. Tests are in
`tests/test_planner.py` and `tests/test_planner_mdp.py`.

### Uncertainty Module — Chapter 5

The Uncertainty Module keeps probability distributions and evidence histories
separate from deterministic Knowledge Base facts. Categorical observations use
exact Bayes updates; confirmed Knowledge Base facts can condition a belief,
while proposed, unknown, and conflicted evidence is not silently promoted to
certainty. Classifier predictions retain their full distribution.

`UncertaintyModule.expected_utility` supplies expected values to a planner by
weighting each outcome by its posterior probability. A bootstrap particle
filter handles noisy continuous measurements and vector-valued states. Reports
include the full posterior, entropy, information gained from modeled evidence,
source records, and optional Brier, log-loss, and expected calibration error
metrics when labeled outcomes are available.

Run `notebooks/04_uncertainty.ipynb` for the categorical, sensor, planning, and
calibration demonstrations. Tests are in `tests/test_uncertainty.py`,
`tests/test_uncertainty_particle_filter.py`, and
`tests/test_uncertainty_knowledge_base.py`.

### Classifier — Chapter 6 and Milestone 6

The task is one supported exercise/rest label per wearable sensor window.
`Classifier` now defaults to a class-balanced random forest with bounded depth
and minimum leaf sizes. The earlier model is available with
`Classifier(algorithm="logistic_regression")`, including score explanations
for both binary classes. Forests expose validation-set permutation importance,
not linear or causal explanations of individual predictions.

`prepare_inertial_window` aligns shared timestamps, converts g and degrees/sec
to SI units, fills small interior gaps, low-pass filters before resampling, and
retains the missing-sample fraction. More than 10% missing samples, missing
boundaries, or insufficient samples require review. The caller standardizes
placement and segments recordings into fixed-duration windows.

`InertialFeatureEngineer` defaults to 25 predictors: gyroscope magnitude RMS,
dominant frequency and autocorrelation in a configurable cadence band,
accelerometer magnitude variance, three gyroscope axis correlations, and
six-axis means, ranges, and low-frequency energies. Sampling and profile
metadata are excluded from predictors. `feature_set="legacy"` preserves the
earlier summaries. Features remain versioned
`sensor_feature(window_id, name, value)` facts.

Numeric summaries use training-only median imputation and missing indicators.
Categories use one-hot encoding. Forest inputs need no scaling; the logistic
baseline scales inputs. Explicit demographic and proxy fields are rejected as
predictors. Consent-based demographic labels belong in
`TrainingExample.subgroups`, separate from `features`. This exclusion list
cannot remove every latent demographic signal from motion.

#### Train and evaluate

`TrainingExample` accepts recording `group_id` and `participant_id`.
`participant_split` reserves approximately 60/10/10/20 percent of participants
for training, tuning, temperature calibration, and testing. The two 10% sets
together form the milestone's validation set. All windows and recordings from
one participant stay together. The helper requires at least ten participants
and every class in every partition. Missing coverage requires more data.
Reserve splits before model development and keep test data untouched.

Calibration and evaluation reject participant and recording overlap with
training. Testing also rejects overlap with the calibration set.

```python
from iaais.classifier import Classifier, participant_split

split = participant_split(real_labeled_examples, random_state=0)
classifier = Classifier(
    supported_exercises={"rest", "squat", "press"},
    supported_sensor_profiles={"wrist"},
).fit(split.training)
importance = classifier.permutation_importance(split.validation)
classifier.calibrate(split.calibration)
evaluation = classifier.evaluate(split.test, bootstrap_samples=200)
```

Macro-F1 is the primary metric. Reports include per-class precision/recall,
confusion matrices, review rate, multiclass Brier, log loss, ten-bin expected
calibration error, and optional participant-bootstrap confidence intervals.
The Brier baseline uses training class frequencies. Review rates include all
eligibility checks and normally equal 100% before deployment validation; they
are not error rates. Keep a later chronological holdout to monitor drift.

#### Deployment and human review

`validate_for_deployment(split.test, required_subgroups=...)` checks:

- Test macro-F1 at least 0.85.
- Calibration on separate participants, ECE at most 0.05, and Brier better
  than the training base-rate predictor.
- Declared audits for `age`, `gender`, `race_ethnicity`, and `disability`.
  Each intended category needs macro-F1 at least 0.80, at least 20 labeled
  windows, and at least three test participants. Declare age bands `18-39`,
  `40-64`, and `65+` as applicable to the intended scope, and include
  adaptive movement groups when that use is intended.
- Explicit exercise/rest and sensor-profile catalogs, class coverage, and
  participant/recording IDs. Missing evidence never passes.

These thresholds and evidence counts are proposed acceptance criteria, not
proof of fairness or measured project performance. Refit or recalibration
clears approval. After tuning on failed test outcomes, reserve new independent
test data rather than repeatedly reusing the same holdout.

Predictions expose full probabilities, normalized entropy, model version,
`REVIEW_REQUIRED` or `PROPOSED`, and `review_reasons`. Probability below 0.60
or entropy above 0.75 triggers review. Probability below 0.80 cannot enter an
automatic draft. Uncalibrated or unaudited models, minors, undeclared ages,
unvalidated subgroups, unsupported profiles, missing/unseen features or
categories, values outside training ranges, and quality flags require review
regardless of confidence. Training ranges are a conservative novelty check;
they cannot detect every unfamiliar exercise.

Pass `PredictionContext` for profile, age, separately held audit groups, and
quality flags. Context never enters the prediction matrix. Approval and all
eligibility checks permit `prediction.eligible_for_draft`; **every final
record still needs client or trainer confirmation**. All KB prediction and
probability facts remain `PROPOSED`, including review candidates. Downstream
modules must honor review flags and `eligible_for_draft`.

The Uncertainty Module receives the complete distribution, timestamps/interval,
profile, quality flags, entropy, review reasons, and model version. Its existing
handoff replaces the posterior instead of multiplying by the prior and counting
the summarized sensor evidence twice. Demographic audit values are not written
to prediction facts or uncertainty evidence.

Run `notebooks/05_classifier.ipynb` for the feature pipeline, participant splits,
calibration, rejected deployment check, and KB/Uncertainty handoff. All notebook
data are synthetic teaching examples. This repository still has no real labeled
exercise dataset or deployable trained model. Model persistence, repetition
counting, technique assessment, and medical/programming decisions are outside
this module. Tests are in `tests/test_classifier.py` and
`tests/test_classifier_milestone6.py`.

### Pattern Recognizer — Chapter 7 and Milestone 7

The primary task is unfamiliar-recording detection. `PatternRecognizer` fits
an isolation forest on reviewed legitimate sensor windows, uses DBSCAN for
exploratory clusters, and exposes a PCA view with loadings and explained
variance. It learns no exercise labels and never assigns a health or technique
meaning to an anomaly. Clusters describe recordings, not types of people.

`PatternWindow` carries the existing engineered features, window/session and
participant IDs, interval, feature version, and `PredictionContext`. Its
`reviewed_normal` field is reviewer-established recording eligibility: True
for reference data, False for a reviewed anomaly, and None for unreviewed
data. It is not an exercise-class target and is not fed to the estimators.
Demographic labels remain in context for auditing, outside the feature matrix.

One baseline supports one sensor/placement profile and feature version. The
default predictors use the five Milestone 6 feature families, with three
axis correlations contributing seven numeric values. Fit uses training-only
median/IQR scaling, removes overlapping reference windows, and caps reference
contributions per participant and session. Reference data require reviewed
eligibility, usable numeric features, adult context, supported profile, and at
least two participants. More than 10% missing samples or other quality
failures are review cases, never imputed into normality.

```python
from iaais.pattern_recognizer import PatternRecognizer

# Each collection contains PatternWindow records from different participants.
recognizer = PatternRecognizer(sensor_profile="wrist")
recognizer.fit(reference_windows)
recognizer.calibrate(validation_windows, target_false_flag_rate=0.05)
audit = recognizer.evaluate(test_windows, required_subgroups=audit_categories)
report = recognizer.validate_for_deployment(
    test_windows, required_subgroups=audit_categories,
)
result = recognizer.recognize(new_window)
```

Calibration uses separate reviewed legitimate validation participants and
sessions. The anomaly score is the negative of `score_samples`; higher values
mean greater novelty, not a probability. A score strictly above the validation
threshold is flagged. Uncalibrated or unaudited models still require review.
Refitting or recalibrating changes version IDs and clears deployment approval.
Known participant, session, and window overlap is rejected; evaluated test
participants cannot later be reused for threshold calibration. Refit or
recalibration requires fresh test participants, sessions, and windows.

DBSCAN uses scaled Euclidean distances and can follow nonspherical connected
regions without equal-covariance assumptions. Scaling cannot establish that
the metric is meaningful, and one density threshold can fragment sparse
legitimate groups. Inspect representative recordings, cluster stability, and
noise rates before interpreting clusters. Inference does not refit DBSCAN:
nearby reference core points must identify exactly one cluster, otherwise the
assignment is `None`. An unassigned cluster alone does not veto a draft.
Isolation forest can flag underrepresented legitimate movements and miss some
unfamiliar ones; novelty detection is not proof of catalog membership.

#### Flagging and demographic audits

The audit reports detector flagging rates, false flags on independently
reviewed legitimate windows, reviewed-anomaly detection, unscorable quality
cases, participant counts, and mean flagging rates per participant. Quality
cases are excluded from detector-rate denominators and reported separately.
Audit comparisons cover both overall flags and legitimate false flags.
Confidence intervals resample whole participants within groups. Missing
demographic labels are counted, never inferred; ratios with a zero denominator
are undefined. Equal overall rates can still hide disparate false-flag rates.

`validate_for_deployment` requires declared `age`, `gender`, `race_ethnicity`,
and `disability` categories, at least 20 legitimate test windows and three
test participants per intended category, at most 5% false flags overall and
per category, and at least ten reviewed anomalies with detection at least
80%. For dimensions with multiple intended categories, the upper 95%
participant-bootstrap bounds must fit a five-percentage-point gap and a 1.5
maximum/minimum rate ratio. Undefined nonzero-disparity ratios, insufficient
coverage, missing intervals, and unscorable test inputs block approval. A
genuinely single-category intended scope cannot establish between-category
fairness and permits no use outside that declared category.

These are proposed engineering acceptance criteria, not measured project
performance or a fairness guarantee. Repeat audits on human-reviewed matched
activities within each supported profile and on later chronological recordings.
After changing features or thresholds in response to a failed test, reserve a
fresh independent holdout. Motion cadence and intensity can still act as
demographic proxies despite excluding explicit demographic predictors.

#### Classifier, Knowledge Base, and Planner integration

`recognize_from_knowledge_base` reuses `sensor_feature(window, name, value)`
facts. It records proposed `cluster_profile`, `pattern_membership`,
`anomaly_observation`, and `pattern_review_reason` evidence with model,
baseline, threshold, interval, profile, and feature provenance. Rules derive
`review_required` facts. New observations supersede prior proposals with
history-preserving retraction, which invalidates their derived review flags.
Confirmed reviewer evidence is not overwritten. Cluster IDs are not Classifier
features, and statistical clusters cannot expand the supported exercise catalog.

Pass the result into `Classifier.predict(..., pattern_result=result)` or
`Classifier.predict_from_knowledge_base(..., pattern_result=result)`. The
window, context, and selected feature values must agree. Pattern review
reasons veto automatic draft eligibility without changing the exercise label
or full probability distribution. The KB prediction retains pattern fact IDs;
the Uncertainty Module receives pattern metadata alongside the unchanged
distribution, without multiplying in a dependent anomaly likelihood.

`plan_pattern_review(planner, window_id)` prepares metadata inspection and a
human review request while leaving the interval unresolved. It requests one
reprocessing attempt only when confirmed `correctable_recording_issue(window)`
and `raw_recording_available(window)` evidence exists. It never claims that
reprocessing succeeded or executes a request. After the caller reports an
outcome or the reviewer corrects evidence, record a fresh observation and use
`previous_plan_id=...` to replan. Final workout confirmation stays with the
client or trainer.

Run `notebooks/06_pattern_recognizer.ipynb` for synthetic sensor features,
clusters, a PCA plot, independent calibration, disparity assessment, and the
Classifier → KB/Uncertainty → Planner review workflow. Its retained outputs
come from a fresh process executing all pure Python cells in order; the
verification container blocks native Jupyter kernel sockets. Use the
`Python (IAAIS)` kernel locally. This repository still contains no real
validated normality baseline or deployable exercise model.

Tests are in `tests/test_pattern_recognizer.py`,
`tests/test_pattern_audit.py`, and `tests/test_pattern_integration.py`.

### MetaMotion raw recording importer

`iaais.sensor_data.load_metamotion_zip` reads paired MetaBase accelerometer and
gyroscope exports directly from a ZIP archive. Epoch milliseconds synchronize
the streams; their elapsed-time origins and row counts need not agree. Each
stream is filtered on its native grid before common resampling, with g and
degrees/sec converted to m/s² and radians/sec. The default rate is the slower
native rate; upsampling above that rate is rejected. More than 10% missing
samples, long gaps, missing boundaries, and incompatible export headers require
review. ZIP members are never extracted.

```python
from iaais.sensor_data import load_metamotion_zip
from iaais.classifier import InertialFeatureEngineer

archive = load_metamotion_zip("data/raw/MetaMotion.zip")
recording = archive.recordings[0]  # Inspect archive.issues before using data.
window = recording.prepare_window(start_s=0, duration_s=4)
features = InertialFeatureEngineer().transform(
    window.accelerometer, window.gyroscope,
    sample_rate_hz=window.sample_rate_hz,
)
```

The supplied archive contains 187 CSV files representing 82 recording groups:
accelerometer exports at 12.5 Hz and gyroscope exports at 25 Hz. Twelve groups
have conflicting alternate exports and are excluded pending review. The 70
unambiguous pairs yield 304 usable nonoverlapping four-second feature windows;
nine additional windows fail quality checks. These counts describe import
inspection, not training or validation results. Filename exercise and
participant prefixes remain unverified hints; placement, demographic context,
recording eligibility, and exercise labels still require confirmation.

Set `IAAIS_METAMOTION_ZIP` to the archive's local path, or place it under
`data/raw/`, to run the real-data appendix in the Chapter 7 notebook. Raw
recordings remain ignored by git. Importer tests use artificial exports in
`tests/test_metamotion.py`.

## WSL setup

From Bash in WSL:

```bash
cd ~/projects/iaais
source iaais_env/bin/activate
```


## Dependencies

Install the direct dependencies into the active environment:

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Jupyter

The environment is registered as the `Python (IAAIS)` kernel. In VS Code, open a notebook, use the kernel picker, and select `Python (IAAIS)`. Run `notebooks/00_environment_check.ipynb` to verify the setup.

## Verification

```bash
python -m pytest
python -m pip check
```

## Streamlit

```bash
streamlit run app.py
```

Never commit `.env`. Keep real API keys out of source control and use `.env.example` only as a template.
