"""Streamlit interface for the IAAIS capstone."""
from pathlib import Path
from time import perf_counter
import json

import pandas as pd
import streamlit as st

from iaais.capstone import VERSION
from iaais.capstone.explain import tree_shap
from iaais.capstone.grounding import configured_generator
from iaais.capstone.workflow import WorkoutSession

st.set_page_config(page_title="IAAIS Workout Review", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parent


@st.cache_resource
def local_generator():
    try:
        return configured_generator()
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


if "workout" not in st.session_state:
    st.session_state.workout = WorkoutSession(local_generator())
    st.session_state.messages = []
session = st.session_state.workout

with st.sidebar:
    st.markdown("### IAAIS")
    st.caption(f"Workout review / v{VERSION}")
    view = st.radio("Workspace", ["Workout review", "System monitor"])
    role = st.radio("Response detail", ["Client", "Coach"],
                    help="Changes vocabulary and detail. Access stays scoped to the synthetic fixture.")
    st.divider()
    st.markdown("**DEMO**")
    st.caption("W01, W02 and W03 · 4 seconds each")
    if st.button("Reset demo session"):
        del st.session_state.workout
        st.session_state.pop("shap_view", None)
        st.rerun()

if view == "Workout review":
    st.title("Workout review")
    st.caption("Synthetic workout fixture. Each label is a suggestion until you confirm it.")
    chat, panel = st.columns([1.8, 1], gap="large")
    with chat:
        st.subheader("Ask about the session")
        examples = ["Classify W01 and explain uncertainty and plan review for DEMO",
                    "Find unusual windows in DEMO", "Inspect the image for W02"]
        query = st.selectbox("Example request", examples, label_visibility="collapsed")
        example = st.button("Run example", type="primary")
        typed = st.chat_input("Ask about W01, W02 or W03", max_chars=350)
        if typed or example:
            user_message = typed or query
            start = perf_counter()
            with st.spinner("Checking the workout record..."):
                reply = session.ask(user_message, role)
            session.events.append({"turn": session.turn, "module": "Turn total",
                                   "ms": round((perf_counter() - start) * 1000, 2),
                                   "status": reply.status})
            st.session_state.messages.append((user_message, reply))
        for message, reply in st.session_state.messages[-8:]:
            with st.chat_message("user"):
                st.text(message)
            with st.chat_message("assistant"):
                st.write(reply.text)
        pending = session.pending
        if pending and st.button(f"Confirm {pending.label} for {pending.window}"):
            if session.confirm(pending):
                st.success(f"Confirmed {pending.label} for {pending.window}.")
            else:
                st.warning("The record changed. Request a new confirmation.")
    with panel:
        st.subheader("Classifier and SHAP")
        window = st.selectbox("Window", list(session.windows))
        if st.button("Explain prediction"):
            pred, pattern, _, _, decision = session._analyze(window)
            baseline, raw, weights = tree_shap(session.windows[window].features, pred.label)
            st.session_state.shap_view = (
                window, pred.label, pred.confidence, baseline, raw, weights[:6], decision.action
            )
        if "shap_view" in st.session_state and st.session_state.shap_view[0] == window:
            window, label, confidence, baseline, raw, weights, decision = st.session_state.shap_view
            st.metric("Classifier estimate", label, f"{confidence:.1%} calibrated score",
                      delta_color="off")
            st.write(f"Decision: {decision}.")
            st.bar_chart(pd.DataFrame(weights, columns=["Feature", "SHAP contribution"]),
                         x="Feature", y="SHAP contribution", horizontal=True, height=245,
                         color="#7756A5")
            st.caption(f"Raw score {raw:.3f}, reference {baseline:.3f}. "
                       "These contributions describe the forest score.")
        st.divider()
        st.markdown("**Confirmed in this demo**")
        st.write(session.confirmed or "No confirmed labels.")
else:
    st.title("System monitor")
    st.caption("Per-session diagnostics from the synthetic demo")
    a, b, c = st.columns(3)
    a.metric("Recorded events", len(session.events))
    b.metric("Session revision", session.revision)
    c.metric("Language model", "Local" if session.generator else "Template")
    st.subheader("Module telemetry")
    st.dataframe(pd.DataFrame(reversed(session.events)), width="stretch", hide_index=True)
    report = ROOT / "artifacts" / "capstone" / "audit.json"
    if report.exists():
        audit = json.loads(report.read_text())
        st.subheader("Synthetic holdout audit")
        st.dataframe(pd.DataFrame(audit["groups"]), width="stretch", hide_index=True)
        st.caption("Decision values describe offline shadow staging. "
                   "This audit does not establish performance with actual clients.")
