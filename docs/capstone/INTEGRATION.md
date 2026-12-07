# IAAIS Milestone 15 Full System Integration

## Question 1 — End-to-End Integration Architecture

IAAIS turns a synthetic wearable session into proposed exercise labels and a review queue inside one Streamlit process. The Foundation configures an isolated demo session and native-rate fixture. Language resolves intent and entities. The sensor path checks timing and shape, runs the Neural Perception probe when available, and passes engineered features to the Classifier and Pattern Recognizer. The optional Vision path processes a synthetic frame without treating its output as a workout observation. The Uncertainty Module records the full class distribution. The Knowledge Base stores proposal, source, and decision facts. The Expert Module applies priority rules, and the Decision Agent chooses a review action. Planner calls bounded A* Search to order unresolved windows. The Generative Interface renders current evidence cards. The figure labels the Python calls, typed records, and session stores.

I made four interface decisions. First, the fixture and serving path use the same versioned extractor with explicit sampling and unit conventions. That reduces silent feature drift. Second, modules return typed records and explicit status, such as a probability distribution or a plan with ordered actions. The orchestration adapter translates those into evidence cards instead of sending internal objects to the decoder. Third, the app caches an analysis by window and revision. Recognition and explanation in the same turn see the same prediction, and a correction invalidates the cache. Fourth, one failed branch returns a definite status and leaves independent results intact. Unavailable generation uses the fixed presentation of verified cards.

## Question 2 — Streamlit Web Application

Workout review contains the interactive query, recent turns, and separate human-confirmation button. Its explanation panel shows the selected window’s calibrated estimate and signed SHAP contributions to the raw forest probability. System monitor shows the current revision, module timings, classifier confidence, retrieval hits, generation and fallback status, and the synthetic fairness report. The app keeps chat, selected window, pending confirmation, and the versioned Knowledge Base in Streamlit session state. Shared model objects contain no conversation history. A browser session can replay the example without a model provider account. Enabling the local checkpoint adds verified card ordering.

The demonstration asks, “Classify W01 and explain uncertainty and plan review for DEMO.” It exercises the Classifier, Pattern Recognizer, Uncertainty Module, Knowledge Base, policy rules, Planner, Search Engine, and Generative Interface. The screenshots show the resulting response and SHAP panel, plus the telemetry view. The fixture does not authorize automatic logging for real clients.

## Question 3 — Integration Failures and Root Cause Analysis

The sprint exposed three distinct interface defects. An uncertainty explanation disappeared from a compound response because the adapter looked for probabilities on the wrong result object. A separate Planner request completed A* but failed to render the review order because the adapter expected an internal search path on the public result. Finally, the first label confirmation worked but a later correction failed when the adapter tried to read matches under the wrong field and called retraction without its required reason. The failure log records the exact symptoms, resolution, and remaining risks.

The fixes use the public posterior, the Planner’s action list, and the Knowledge Base’s query matches plus a retraction reason. Regression checks require all three cards in the compound query, reject a stale confirmation, and verify that the superseded label is no longer active. Failure statuses remain visible so a partial response cannot masquerade as a complete turn.

## Question 4 — Production Readiness Assessment

The readiness table rates the local demonstrator against five criteria. Validation passes for the demo input contract, while latency, observability, and automated delivery are partial. The system has no production access control. It binds locally to a public fixture, which is an appropriate boundary for the course run. A pilot would add authenticated, server-side data isolation, independent model validation, and load and failure tests before permitting any actual workout records. That difference matters more than improving the appearance of the demo.
