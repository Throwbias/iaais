# CSC5350 Final Capstone

IAAIS is a local, review-first workout-logging demonstration. The final release
uses simulated wearable signals. It displays proposed exercise labels,
uncertainty, and a review plan. Real client deployment requires independent
validation, permission checks, and data governance.

## Run the demo

Use Python 3.12 in a clean virtual environment.

    python -m pip install -r requirements-capstone.txt
    python -m streamlit run app.py

The local app runs in template mode by default. The query, proposal, review,
SHAP, and monitoring paths work in this mode. To enable the optional CPU models:

    python -m pip install -r requirements-capstone-neural.txt
    python scripts/capstone_setup_models.py --model-dir models/smollm2
    IAAIS_LOCAL_MODEL_DIR="$PWD/models/smollm2" python -m streamlit run app.py

The setup script downloads the pinned SmolLM2 checkpoint and TorchVision's
EfficientNet weights. Query execution only loads local files. The Vision tab
uses generated public poses, and the wearable encoder trains briefly on
synthetic data when first called.

In **Workout review**, choose a window and compare the suggested exercise with
its acceleration and angular velocity traces. Keep or change the exercise and
click **Confirm label**. No chat command is required. **Explain prediction**
shows TreeSHAP for that window. For the guided chat example, select **Coach**
and expand **Ask about the demo**. **System monitor** shows per-turn telemetry
and synthetic holdout metrics.

In **System monitor → Module walkthrough**, select a synthetic window and
click **Run module walkthrough**. Play the recorded movement and step through
the exercise suggestion, review note, queue, and explanation. W02 shows an
unusual sensor pattern and why it needs review. Confirm an exercise in the
walkthrough to remove that window from the live review queue. Open
**What did the app do here?** for the official module names and their outputs,
or show the extra signal and image checks to inspect the two diagnostic paths.
The same review queue is available in **Workout review**. The
**Uploaded workouts** view describes which processing paths apply to imported
recordings. Open **How this set was analyzed** in the upload view for that
set’s sensor timing, label source, and rep estimate. The confidence calculator
and saved wrist experiment are under **System monitor → Instructor tools**.

With SmolLM2 enabled, type a question such as “Why should I review W01?” in
**Ask about the demo**. Follow up with “What is the confidence?” to use the
currently selected window, then switch to **Coach** and ask again. The chat
shows the model's explanation and the workout evidence it received. If the
model is unavailable, gives an empty reply, or supplies a number or citation
missing from the evidence, the chat labels the template response. The source evidence below each model
reply lets readers check its claims.

For your own data, open **Import recording** and upload a MetaMotion ZIP with
paired accelerometer and gyroscope CSVs. Choose a set and press **Play** to
replay the wrist signals. You can scrub the timeline and jump to the estimated
rep peaks. For a supported exercise, an illustration moves through each
estimated rep. The wrist data gives the timing, and the illustration shows a
typical movement for the displayed exercise.

The playback shows whether the exercise came from similar reference recordings,
the filename, or your review. In **Workout assistant**, try “Jump to rep 3 in
Set 2,” then say “Show me that again” to replay the estimated rep. The player
uses the wrist markers for the currently selected workout day. The assistant
can also explain the suggested exercise and compare two sets from that day.
**Show rep times** lists the estimated markers directly. Check the exercise
and rep count, leave the count blank if unknown, and save the set. The active
workout stays open when you switch workspace views during the browser session.
Download saved sets from the day log before clearing or replacing the workout.

The draft log shows a suggestion or Unknown for each recording. The filename-blind
scorecard holds out whole UTC days, or one recording at a time for single-day
archives. It compares predictions to filename hints, not verified ground truth.
Supply independent counts as a CSV with Recording and Reps columns to score reps.
Download confirmed feature summaries under Reference library and load that JSON
with a later workout to reuse labels without storing raw traces.

## Reproduce evidence

    python -m pytest -q --ignore=tests/test_environment.py
    python scripts/capstone_audit.py
    python scripts/capstone_prompts.py models/smollm2

The base test command excludes the original environment-installation smoke
suite, which requires all dependencies in the original requirements.txt.
The full suite runs when both sets are installed.

- [System Card](SYSTEM_CARD.md)
- [Integration report](INTEGRATION.md)
- [Integration failure log](failure_log.json)
- [Audit JSON and SHAP plots](../../artifacts/capstone/)
