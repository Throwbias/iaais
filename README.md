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

## Current implementation status

The repository began as an environment scaffold. The implemented course
components currently reach Chapter 6: the Chapter 2 Search Engine in
`src/iaais/search_engine/`, the Chapter 3 Knowledge Base in
`src/iaais/knowledge_base/`, the Chapter 4 Planner in
`src/iaais/planner/`, the Chapter 5 Uncertainty Module in
`src/iaais/uncertainty/`, and the Chapter 6 Classifier in
`src/iaais/classifier/`.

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
