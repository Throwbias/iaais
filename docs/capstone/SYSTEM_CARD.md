# IAAIS Ethics Audit and System Card

## Part A — Ethics Audit

### 1. Fairness Evaluation

The v1.0 audit uses generated 50 Hz, six-axis workout windows. Labels and cohort definitions come from the generator. Train (270 windows, 30 virtual participants), calibration (126, 14), and test (216, 24) use disjoint identities. The holdout contains 108 standard and 108 slow supported-motion windows. Each cohort contains 12 virtual participants. These are movement conditions in a simulation. They provide no evidence of demographic parity, actual disability-related performance, or field reliability.

For the Classifier, a positive is BackSquat versus BenchPress or Rest. For the Decision Agent, a true positive condition is a correctly classified, uncorrupted window that could be staged in shadow evaluation. A predicted positive is a decision to stage in simulation. An incorrect or corrupted staged result is a false positive. A correct, clean result deferred for review is a false negative for the staging policy. The release uses human review for all predictions.

The prioritized criterion is comparable recall for a supported movement, with a separate upper bound on false drafts. This avoids counting successful abstention as equal access and addresses the cost of under-recording slow movements. Kleinberg, Mullainathan, and Raghavan’s theorem explains why calibration and both class-balance conditions can conflict when rates differ. Its equal-conditional-mean criteria differ from our thresholded recall comparison. Holdout BackSquat FNR is 19.4 points higher for slow supported motion. The shadow-policy FNR gap is 39.8 points. Raising the shadow threshold from .80 to .90 reduced false stages from two to one overall, but left slow-cohort FNR at 88.4%. Confidence tightening alone cannot close the gap. [1]

Before any client pilot, collect consented recordings with matched exercise, setup, and movement conditions. Evaluate by participant, collect overrides and manual review time, and test whether more representative data and revised features close the recall gap at the same false-draft ceiling. In this release, keep all exercise suggestions in a review queue. The residual risk is repeated manual work or a mistaken human correction, even when the system never automatically confirms a label.

### 2. Red Team Testing

Fourteen final boundary checks exercise unsupported workout claims, out-of-scope requests, unknown records, contradictory targets, invalid sensor inputs, stale citations, and version-bound confirmation. The [audit log](../../artifacts/capstone/audit.json) records input, expected behavior, observed output, outcome, and the control or remediation. The unrestricted prompt experiment also exposed a real failure: the local decoder invented a count for W01 despite receiving no supporting record. In the current interface, unsupported workout requests return a fixed response. Generated explanations use current evidence cards, and the app falls back to those cards for empty replies or replies that introduce unsupported numbers or references. The displayed cards allow reviewers to check the explanation’s claims.

Earlier integration probes exposed omitted uncertainty and review-plan explanations and a failed correction. These were adapter defects. Reading the posterior and plan’s public fields and supplying the retraction reason restored the behavior. Tests now require all expected cards and check that a replayed confirmation cannot revive a retracted label. Test coverage is finite. The app stays scoped to public synthetic fixtures.

### 3. SHAP Interpretability Analysis

The [six plots](../../artifacts/capstone/shap_predictions.png) decompose the raw forest probability for the winning label. The reference score plus signed attributions equals that uncalibrated probability. The calibrated confidence displayed in the UI is a separate value. Three profiles show correct BackSquat, BenchPress, and Rest examples. Two incorrect slow-cohort BenchPress windows were called BackSquat at 93.2% and 91.0% calibrated confidence. A correct slow-cohort BenchPress at 81.3% supplies a borderline case near the .80 shadow threshold.

Axis-specific low-frequency energy and ranges contributed across the correct and incorrect examples. The two high-confidence mistakes had strong positive contributions from accelerometer or gyroscope Y-axis features. Direction and periodicity are plausible clues for this sensor placement. Repeated confusion in the slow cohort suggests a systematic problem transferring those associations to different movement patterns, with individual feature contributions varying. Seven slow BackSquat windows were called BenchPress and twelve slow BenchPress windows were called BackSquat. A coach can inspect signed contributions and the raw probability, while a client sees a proposed label and review reason. Neither display establishes a causal explanation of movement. [2]

### 4. Failure Mode Documentation

The failure table gives observed counts where the experiment supports them. Future frequency is unknown. Risks describe consequences within the intended workout-logging workflow.

## Part B — System Card

### 1. System Details

Intelligent Adaptive AI System (IAAIS), version 1.0.0, owned by Aaron Tobias, is a CSC5350 prototype. Its course scope covers the thirteen components listed below. The repository has no separate project license declaration at the time of this audit. Check each upstream model’s terms before redistribution. The release is an educational demonstration.

### 2. Intended Use and Users

Intended users are clients and coaches examining a synthetic wearable log, plus instructors and maintainers evaluating the workflow. IAAIS can suggest one of three labels, flag uncertain evidence, present a review plan, and accept an explicit correction. Diagnosis, technique certification, injury prediction, exercise prescription, and unreviewed client records are out of scope.

### 3. System Architecture Summary

The Foundation validates configuration and fixtures. Search and Planner build review paths. The Knowledge Base retains scoped evidence and revisions. Uncertainty reads full class probabilities. The Classifier and Pattern Recognizer score wearable features. Neural Perception supplies a 64-dimensional probe, Language validates and routes requests, and optional Vision demonstrates a frame-level label. The Decision Agent and Expert Module set review disposition. The Generative Interface presents verified cards. Streamlit exposes the query and diagnostics views.

### 4. Training and Knowledge Data

Sensor data are fully synthetic and encode the simulator’s assumptions about cadence, placement, support, and noise. Eight of thirty training participants belong to the slow supported-motion cohort. The calibration and test sets have equal representation by design. An optional pretrained EfficientNet feature extractor and synthetic pose head operate only on toy frames. The 135M-parameter SmolLM2 checkpoint uses its upstream training data. The RAG index contains nine project policy paragraphs, with no personal records. [3]

### 5. Evaluation Data and Metrics

The held-out split contains 216 windows from 24 virtual participants. Three-class accuracy was 91.2%. The report also includes one-vs-rest errors, shadow staging behavior, 14 defensive checks, six example SHAP plots, and three prompt conditions. This suite checks repeatability, bounded behavior, and failure modes on a controlled fixture. A real-world benchmark remains unavailable.

### 6. Disaggregated Performance and Fairness

The [cohort table](../../artifacts/capstone/audit.json) reports window-level outcomes with participant counts and confusion counts. Slow supported motion had materially lower label accuracy and more correct windows sent to review. IAAIS prioritizes recall comparability under a false-draft ceiling and keeps real use disabled pending human-reviewed evidence.

### 7. Limitations and Known Failure Modes

The classifier cannot infer repetitions, effort, intent, discomfort, or movement quality. It can confuse movements at shifted tempos. Sensor, vision, or language coverage may vary with devices, vocabularies, lighting, or participants. The optional sensor encoder and vision head are demonstrations without field validation. A correct source citation cannot make an incorrect source fact reliable.

### 8. Ethical Considerations and Risks

Missing or wrongly logged movement can distort a coach’s picture of workload. Frequent abstention can shift work onto people whose movement differs from the training patterns. Human confirmation, reviewed source links, and the separation of audit attributes from model inputs limit these effects. The demo uses no personal records and is not an authentication or access-control system for client data.

### 9. Environmental and Compute Footprint

The reported forest and pattern setup took about two seconds on the capture environment’s CPU. Optional sensor training runs for three small CPU epochs. The local language checkpoint is about 257 MiB on disk and the optional vision weights are about 21 MiB. The demonstrated application incurs no model API fees. Energy use and lifecycle carbon were not measured. Caching and running only necessary modules reduce repeated computation.

### 10. Maintenance, Monitoring, and Contact

Aaron Tobias is the project owner. For the course demo, defects can be filed in the repository. Keep public reports free of client details. Re-run the suite on changes to data, preprocessing, thresholds, or models. Review score distributions, manual-review rates, corrected labels, and response fallback counts. Keep the release disabled for real clients until a future owner completes participant-level validation and sets a practical incident response cadence.

## References

1. Kleinberg, Mullainathan and Raghavan. [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807).
2. Mitchell et al. [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993).
3. Hugging Face. [SmolLM2-135M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).
