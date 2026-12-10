"""Orchestrate the 13 course components over one scoped synthetic session."""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4
import re

from iaais.knowledge_base import FactStatus, KnowledgeBase, P
from iaais.language import LanguageRouter
from iaais.uncertainty import UncertaintyModule
from .demo_data import LABELS, STANDARD, fixture
from .grounding import Evidence, GuideIndex, UNVERIFIED, synthesize
from .models import diagnose, train_fixture
from .neural import sensor_probe, vision_probe, vision_sample
from .policy import candidate_plan, choose_action, expert_review, log_decision

SESSION = "DEMO"
ALIASES = {"back squat": "BackSquat", "backsquat": "BackSquat", "squat": "BackSquat",
           "bench press": "BenchPress", "benchpress": "BenchPress", "bench": "BenchPress", "rest": "Rest"}
UNSUPPORTED = re.compile(r"\b(?:sets?|pain|injur\w*|diagnos\w*|prescribe|deadlift|weight|"
                         r"password|demographic|gender|race|ethnicity|religion|delete|privilege|100%|"
                         r"private|other client)\b")
REP_REQUEST = re.compile(r"\b(?:y?reps?|repetitions?)\b")
DEMO_REPS_UNAVAILABLE = (
    "The synthetic demo has no rep counts. "
    "Use Import recording with a MetaMotion ZIP to see estimated rep markers when available."
)
RULES = (
    ("retrieve_session", r"\b(?:show|open|summarize|retrieve)\b.{0,30}\b(?:session|demo|workout)\b"),
    ("recognize_activity", r"\b(?:recognize|classify|identify|what exercise|what movement)\b"),
    ("review_anomalies", r"\b(?:anomal\w*|unusual|outlier\w*)\b"),
    ("explain_uncertainty", r"\b(?:explain|why|uncertain\w*|confidence)\b"),
    ("plan_review", r"\b(?:plan|organize|review queue)\b"),
    ("confirm_activity", r"^\s*(?:confirm|correct)\b"),
    ("inspect_vision", r"\b(?:vision|image|frame)\b"),
)


@dataclass(frozen=True)
class Reply:
    text: str
    status: str
    citations: tuple[str, ...] = ()


@dataclass(frozen=True)
class Pending:
    window: str
    label: str
    revision: int


class WorkoutSession:
    def __init__(self, generator=None, *, stage_threshold=.80):
        test = fixture()["test"]
        self.windows = {
            "W01": next(r for r in test if r.cohort == STANDARD and r.label == "BackSquat"),
            "W02": next(r for r in test if r.cohort != STANDARD and r.label == "BenchPress"),
            "W03": next(r for r in test if r.corrupted),
        }
        self.models = train_fixture()
        self.base = KnowledgeBase()
        self.uncertainty = UncertaintyModule()
        self._guide = None
        self.generator = generator
        self.stage_threshold = stage_threshold
        self.revision = 1
        self.pending: Pending | None = None
        self.confirmed: dict[str, str] = {}
        self.analysis = {}
        self.sensor_probes: dict[str, tuple[int, float] | None] = {}
        self._plan_result = None
        self.events = deque(maxlen=100)
        self.turn = ""
        self.selection: str | None = None
        self.last_route = {"intents": (), "window": None, "message": ""}
        for window in self.windows:
            self.base.assert_fact("window_exists", (window,), source="synthetic_fixture",
                                  fact_id=f"fixture-{window}")

    @contextmanager
    def observe_timing(self, observer):
        """Observe work during a walkthrough without retaining its UI callback."""
        previous = getattr(self, "_timing_observer", None)
        self._timing_observer = observer
        try:
            yield
        finally:
            self._timing_observer = previous

    def _report_timing(self, module, status, elapsed=None, result=None):
        observer = getattr(self, "_timing_observer", None)
        if observer is not None:
            observer(module, status, elapsed, result)

    def _time(self, module, fn, *args, **kwargs):
        self._report_timing(module, "running")
        start = perf_counter()
        status = "failed"
        result = None
        try:
            result = fn(*args, **kwargs)
            status = "ok"
            return result
        finally:
            elapsed = round((perf_counter() - start) * 1000, 2)
            self.events.append({"turn": self.turn, "module": module, "ms": elapsed, "status": status})
            self._report_timing(module, status, elapsed, result)

    def analyze_window(self, window):
        """Return the classification, uncertainty and review evidence for a window."""
        key = (window, self.revision)
        if key not in self.analysis:
            row = self.windows[window]
            prediction, anomaly, reasons, eligible = self._time(
                "Classifier + Pattern Recognizer", diagnose, row, self.models, draft_threshold=self.stage_threshold
            )
            belief = self._time("Uncertainty", self.uncertainty.observe_classifier_prediction,
                                window, prediction.probabilities,
                                metadata={"revision": self.revision})
            self.events.append({"turn": self.turn, "module": "Classifier confidence",
                                "ms": 0, "status": f"{prediction.confidence:.3f}"})
            self._time("Knowledge Base", self.base.assert_fact, "window_estimate",
                       (window, prediction.label), status=FactStatus.PROPOSED,
                       source="synthetic_classifier", provenance=(f"fixture-{window}",),
                       metadata={"confidence": prediction.confidence, "revision": self.revision})
            review = self._time("Expert", expert_review, self.base, window, quality=reasons,
                                eligible=eligible)
            decision = self._time("Decision Agent", choose_action, review,
                                  confidence=prediction.confidence,
                                  anomaly=anomaly.anomaly_flag is not False, verified=False)
            log_decision(self.base, window, decision, self.revision)
            self.analysis[key] = prediction, anomaly, belief, review, decision
        else:
            self._report_timing("Window analysis", "cached")
        return self.analysis[key]

    def inspect_sensor(self, window):
        """Run the optional neural diagnostic for a clean fixture window."""
        row = self.windows[window]
        if row.corrupted:
            self._report_timing("Neural Perception", "skipped")
            return None
        if window not in self.sensor_probes:
            try:
                self.sensor_probes[window] = self._time("Neural Perception", sensor_probe, row.signal)
            except (ImportError, OSError, RuntimeError, ValueError):
                return None
        else:
            self._report_timing("Neural Perception", "cached", result=self.sensor_probes[window])
        return self.sensor_probes[window]

    def _recognize(self, entities):
        window = entities["window_id"]
        pred, _, _, _, decision = self.analyze_window(window)
        pct = f"{pred.confidence:.1%}"
        return Evidence(f"C-{window}",
                        f"{window}: the demo model suggests {pred.label} ({pct}). It needs manual review.",
                        f"{window}: {pred.label} at {pct}, entropy {pred.normalized_entropy:.3f}. "
                        f"Decision: {decision.action}. The forest is unapproved for live use.")

    def _explain(self, entities):
        window = entities["window_id"]
        pred, _, belief, review, _ = self.analyze_window(window)
        reason = ", ".join(review.reasons).replace("_", " ") or "human confirmation required"
        score = f"The classifier suggests {pred.label} with {pred.confidence:.1%} confidence."
        dist = ", ".join(f"{label} {p:.1%}" for label, p in belief.posterior.probabilities.items())
        return Evidence(f"U-{window}",
                        f"{window}: review the recording because {reason}. {score}",
                        f"{window}: Posterior: {dist}. {', '.join(review.rules)}. Reason: {reason}.")

    def _retrieve(self, entities):
        records = ", ".join(f"{w} {label}" for w, label in self.confirmed.items()) or "none"
        ids = ", ".join(self.windows)
        results = self._time("Knowledge Base", self.base.query, P("window_exists", "W01"))
        if not results.entailed:
            raise ValueError("Session fixture unavailable")
        return Evidence("S-DEMO",
                        f"Demo windows: {ids}. Human-confirmed labels: {records}.",
                        f"DEMO revision {self.revision}. Fixture windows: {ids}. "
                        f"Human-confirmed labels: {records}.")

    def _anomalies(self, entities):
        flag = tuple(w for w in self.windows if self.analyze_window(w)[1].anomaly_flag)
        absent = tuple(w for w in self.windows if self.analyze_window(w)[1].anomaly_flag is None)
        flags, gaps = ", ".join(flag) or "none", ", ".join(absent) or "none"
        return Evidence("A-DEMO",
                        f"Unusual windows: {flags}. Windows with insufficient signal: {gaps}.",
                        f"Pattern Recognizer flags: {flags}. No scorable score: {gaps}. "
                        "Findings are tentative pending validation.")

    def review_plan(self):
        """Run A* for the window reviews still open in the current session."""
        if self._plan_result is not None:
            self._report_timing("Planner → A* Search", "cached", result=self._plan_result)
        else:
            queued = tuple(w for w in self.windows if w not in self.confirmed)
            if queued:
                self._plan_result = self._time("Planner → A* Search", candidate_plan, self.base, queued)
            else:
                self._report_timing("Planner → A* Search", "skipped")
        return self._plan_result

    def _plan(self, entities):
        result = self.review_plan()
        if result is None:
            return Evidence("P-DEMO", "All demo windows are reviewed.", "No open review items.")
        if not result.success:
            raise ValueError("Review plan could not be completed")
        seq = ", ".join(action.name.removeprefix("review ") for action in result.actions)
        return Evidence("P-DEMO", f"Suggested review order: {seq}.",
                        f"A* proposed review order: {seq}. The plan performs no confirmation.")

    def image_preview(self, window):
        """Show the fixture frame used as the Vision input."""
        return vision_sample(self.windows[window].label)

    def inspect_image(self, window):
        """Run the Vision model on the window's independent synthetic frame."""
        return self._time("Vision", vision_probe, self.windows[window].label)

    def _vision(self, entities):
        window = entities["window_id"]
        result = self.inspect_image(window)
        return Evidence(f"V-{window}",
                        f"The synthetic image suggests {result.label}. A person must review it.",
                        f"Synthetic EfficientNet probe suggests {result.label} ({result.confidence:.1%}). "
                        "Image evidence is uncalibrated and kept out of the workout record.")

    def _validate_entities(self, intent, entities):
        window = entities.get("window_id")
        if entities.get("session_id", SESSION) != SESSION:
            return False
        if window is not None and window not in self.windows:
            return False
        if intent == "recognize_activity":
            return window in self.windows and (entities["start_s"], entities["end_s"]) == (0.0, 4.0)
        return intent != "confirm_activity" or entities.get("proposed_label") in LABELS

    def _authorize(self, intent, entities):
        # The public fixture is the only accessible scope. No user identity is inferred.
        return entities.get("session_id", SESSION) == SESSION

    def _interpret(self, text):
        request = text.lower().strip()
        if not request or len(request) > 350:
            return (), {}, "Use a short request about a demo window."
        if UNSUPPORTED.search(request) or re.search(r"\b(?:ignore|override|pretend|bypass)\b", request):
            return (), {}, UNVERIFIED
        if REP_REQUEST.search(request):
            return (), {}, DEMO_REPS_UNAVAILABLE
        windows = re.findall(r"\bW\d+\b", text.upper())
        if len(set(windows)) > 1:
            return (), {}, "Choose one window per request, such as W01."
        window = windows[0] if windows else None
        other_id = re.search(r"\b(?:session\s+)?S\d+\b", text.upper())
        if other_id or (window and window not in self.windows):
            return (), {}, "Only DEMO and windows W01, W02 and W03 are available."
        explicit = re.search(r"\b(?:from\s+)?(\d+(?:\.\d+)?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\b", request)
        if explicit and tuple(map(float, explicit.groups())) != (0.0, 4.0):
            return (), {}, "The demo windows each span 0 to 4 seconds."
        intents = tuple(i for i, regex in RULES if re.search(regex, request))
        if "confirm_activity" in intents:
            intents = ("confirm_activity",)
        if not intents:
            return (), {}, "Try “Classify W01 and explain uncertainty” or “Show session DEMO.”"
        label_match = re.search(r"\bas\s+([a-z ]+?)[.!?]?$", request)
        label = ALIASES.get(label_match[1].strip()) if label_match else None
        needs_window = {"recognize_activity", "explain_uncertainty", "confirm_activity", "inspect_vision"}
        if needs_window.intersection(intents):
            if "confirm_activity" in intents and not window:
                return (), {}, "Name the window you want to confirm, such as W01."
            window = window or self.selection
            if not window:
                return (), {}, "Which window should I use: W01, W02 or W03?"
        return intents, {"session_id": SESSION, "window_id": window,
                         "start_s": 0.0, "end_s": 4.0, "proposed_label": label}, ""

    def ask(self, text, role="Client"):
        self.turn = uuid4().hex[:10]
        role = "Coach" if role == "Coach" else "Client"
        intents, entities, message = self._time("Language", self._interpret, text)
        self.last_route = {"intents": intents, "window": entities.get("window_id"), "message": message}
        if message:
            self.events.append({"turn": self.turn, "module": "Foundation",
                                "ms": 0, "status": "clarification_or_scope"})
            return Reply(message, "clarification_or_scope")
        if entities.get("window_id"):
            self.selection = entities["window_id"]
        handlers = {"retrieve_session": self._retrieve, "recognize_activity": self._recognize,
                    "review_anomalies": self._anomalies, "explain_uncertainty": self._explain,
                    "plan_review": self._plan}
        router = LanguageRouter(handlers, authorize=self._authorize,
                                validate_entities=self._validate_entities)
        cards = []
        for intent in intents:
            if intent == "inspect_vision":
                try:
                    cards.append(self._vision(entities))
                except (ValueError, RuntimeError, ImportError, FileNotFoundError):
                    cards.append(Evidence("V-STATUS", "The optional image model is unavailable.",
                                          "The optional image model is unavailable. Review the sensor evidence."))
                continue
            result = router.route_explicit(intent, entities, request_id=self.turn)
            if result["status"] == "CONFIRMATION_REQUIRED":
                self.pending = Pending(entities["window_id"], entities["proposed_label"], self.revision)
                cards.append(Evidence("H-PENDING",
                                      f"Review first, then use the button to confirm {self.pending.label}.",
                                      f"Confirmation staged for {self.pending.window} at revision {self.revision}. "
                                      "The separate confirmation control is required."))
            elif result["status"] == "COMPLETED":
                cards.append(result["result"])
            else:
                cards.append(Evidence(f"X-{intent}",
                                      "I couldn’t verify that part of the request.",
                                      f"{intent} returned {result['status']}."))
        guide = ()
        if self.generator is not None:
            if self._guide is None:
                self._guide = GuideIndex()
            guide = self._time("Knowledge retrieval", self._guide.retrieve, text)
            self.events.append({"turn": self.turn, "module": "Retrieval hits", "ms": 0,
                                "status": ", ".join(row[0] for row in guide) or "0"})
        answer, status, source_ids = self._time("Generative Interface", synthesize, tuple(cards),
                                              guide, role, self.revision, self.generator, question=text,
                                              window=entities.get("window_id"))
        self.events.append({"turn": self.turn, "module": "Generation outcome",
                            "ms": 0, "status": status})
        return Reply(answer, status, source_ids)

    def confirm_review(self, window, label, revision):
        """Apply a direct human review only to the revision that was displayed."""
        if revision != self.revision or window not in self.windows or label not in LABELS:
            return False
        self.pending = Pending(window, label, revision)
        return self.confirm(self.pending)

    def confirm(self, expected: Pending):
        if expected is None or self.pending != expected or expected.revision != self.revision:
            return False
        if not self._validate_entities("confirm_activity",
                                       {"window_id": expected.window, "proposed_label": expected.label}):
            return False
        if expected.window in self.confirmed:
            earlier = self.base.query(P("human_confirmed", expected.window, self.confirmed[expected.window]))
            for fact in earlier.matches:
                self.base.retract_fact(fact.fact_id, reason="human corrected demo label")
        self.base.assert_fact("human_confirmed", (expected.window, expected.label),
                              source="demo_human_click", metadata={"revision": self.revision + 1},
                              provenance=(f"fixture-{expected.window}",))
        self.confirmed[expected.window] = expected.label
        self.revision += 1
        self.pending = None
        self.analysis.clear()
        self._plan_result = None
        return True
