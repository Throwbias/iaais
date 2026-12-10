# IAAIS project handoff

Written 2026-12-10 13:29 CST (America/Chicago).

This is a snapshot of the project and conversation at the time above. Verify the branch, diff, running service, and any GitHub issue or PR before acting.

## Start here

- This is the CSC5350 Intelligent Adaptive AI System capstone, a local Streamlit app for interpreting and reviewing wearable exercise recordings. The professor should be able to see what the AI and each course module actually contribute.
- Read `AGENTS.md` and the linked `docs/agents/` files first. Project issues belong in GitHub Issues for [Throwbias/iaais](https://github.com/Throwbias/iaais/issues).
- The primary checkout is the repository root. The starting capstone baseline was `9c2cf40`. This handoff describes the work developed after that baseline. Check the current Git history and preserve any working-tree edits. `iaais-demo/` is a separate nested checkout. Run and edit the root app.
- The demo health endpoint responded on port 8501. Local model files and Python environments are ignored by Git. A fresh checkout will need its own setup.

## What changed

1. **Real upload and review.** The MetaMotion ZIP importer pairs accelerometer and gyroscope data using their timestamps. The app suggests labels from similar wrist recordings or shows a filename hint, estimates repeated motion peaks, and lets a person edit and save each set. Playback shows the sensor signal and a typical exercise sketch timed to estimated peaks. The active upload, reference library, and edits survive switching views in the same browser session. Export the log before replacing or clearing the workout.
2. **Workout assistant.** SmolLM2 helps choose a playback action for natural-language requests and can write short explanations or comparisons. Try “Show me the third rep in Set 2,” then “Show me that again.” The app resolves and validates set and rep references against the active day. It supplies the timestamp from recorded markers, moves the player, and can replay the estimated rep segment. Rep counts, timing, and filename-only explanations come directly from evidence. The UI identifies model-assisted actions and evidence-only replies.
3. **Course walkthrough.** The course models run on synthetic trunk-sensor windows in a separate workflow. The user disliked the earlier dark neon status grid and wanted to see what changed. The current warm workout-journal view plays the selected signal, reveals label scores, shows the reason for review, and lets the viewer confirm an exercise. That confirmation writes to the Knowledge Base and changes the actual A* review queue. **What did the app do here?** shows the official module names and observed outputs. The extra signal and image checks show Neural Perception and Vision separately. The confidence calculator and historical wrist experiment are in Instructor tools.
4. **Cleanup and grounding.** AirPods code, UI, tests, docs and the Windows relay were removed. The audit script was repaired and its JSON regenerated with the pinned dependencies. The demo rejects generated claims about technique or safety and cross-window claims in selected-window replies. Both “how many reps” and the reported typo receive a plain explanation that the synthetic fixture has no rep counts.

## Code map

| Area | Start with |
| --- | --- |
| Streamlit screens and theme | `app.py`, `.streamlit/config.toml`, `.streamlit/iaais.css` |
| MetaMotion import, reference matching and playback | `src/iaais/sensor_data/metamotion.py`, `workout.py`, `playback.py`, and `playback.html` in that package |
| Assistant routing, exact rep answers and model prompts | `src/iaais/capstone/playback_assistant.py`, `upload_explanation.py`, `grounding.py` |
| Synthetic session, trace and visual story | `src/iaais/capstone/workflow.py`, `walkthrough_run.py`, `walkthrough_view.py`, `walkthrough_signal.html`, `module_walkthrough.py` |
| Reproducibility and course scope | `docs/capstone/README.md`, `docs/capstone/INTEGRATION.md`, `docs/capstone/SYSTEM_CARD.md`, `scripts/capstone_audit.py`, `artifacts/capstone/audit.json` |

## Run and verify

From the root of this workspace, the existing setup uses `iaais_env/bin/python`. The separate `.venv` previously lacked the app and test dependencies. For a fresh environment, follow the capstone README.

```bash
PYTHONPATH=src TORCH_HOME="$PWD/models/torch" \
  IAAIS_LOCAL_MODEL_DIR="$PWD/models/smollm2" \
  MPLCONFIGDIR=/tmp/iaais-mpl iaais_env/bin/python -m streamlit run app.py --server.port 8501

MPLCONFIGDIR=/tmp/iaais-mpl iaais_env/bin/python -m pytest -q

PYTHONPATH=src MPLCONFIGDIR=/tmp/iaais-mpl \
  iaais_env/bin/python scripts/capstone_audit.py --output /tmp/iaais-audit-check
```

- The latest verified full suite had **194 passing tests**. The repaired standalone audit previously passed all **14 checks**. Use a temporary output directory when auditing locally to avoid overwriting the checked-in results with metrics from a different dependency stack.
- [Course walkthrough](http://127.0.0.1:8501/?view=modules) → select W02 → **Run module walkthrough**. The expected leading label is bench press at about 77.9%, with an unusual sensor pattern. Confirm bench press under **Review queue**. W02 should leave the live queue.
- [Upload demo](http://127.0.0.1:8501) → **Import recording**. `/tmp/iaais-synthetic-playback.zip` exists in this environment and has estimated reps for testing. It is a temporary synthetic fixture. Recent browser checks covered playback, assistant jumps and replay, upload persistence, the live queue change, mobile layouts, and reduced motion.

## Boundaries worth preserving

- Course-model scores and validation apply to the synthetic fixture. Uploaded MetaMotion sets use a separate nearest-reference wrist matcher, peak detection, and human approval. The illustration shows a typical exercise timed to estimated peaks.
- SmolLM2-135M has produced plausible but unsupported explanations in live runs. Numeric and scope checks catch specific errors. Preserve evidence-first fallbacks and keep exact counts, timestamps, and decisions grounded in the app state. Neural Perception and Vision are course diagnostics.
- Keep the main experience plain and human. The user prefers the warm journal, sketch, and visible cause-and-effect over glowing AI branding. Make room for instructor details without interrupting the upload and review flow.

## Suggested skills

- `diagnosing-bugs` for a reported issue with playback, Streamlit state, or model behavior.
- `code-review` for auditing a branch or comparing changes against the request and repository practices.
- `prototype` for exploring a new walkthrough or interaction before committing to a redesign.
