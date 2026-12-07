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

Select **Coach**, run **Classify W01 and explain uncertainty and plan review for
DEMO**, and use **Explain prediction** to see TreeSHAP for W01. Open **System
monitor** to inspect per-turn telemetry and the synthetic holdout metrics.
Type **Confirm W01 as squat** to stage a confirmation. The button executes the
human action against that revision.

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
