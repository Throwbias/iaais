"""Review-first expert rules and utility policy from Milestones 11 and 12."""
from dataclasses import dataclass

from iaais.knowledge_base import FactStatus, KnowledgeBase
from iaais.planner import GoalSpec, Planner, PlanningAction, fact_key


@dataclass(frozen=True)
class Review:
    disposition: str
    rules: tuple[str, ...]
    reasons: tuple[str, ...]


def expert_review(kb: KnowledgeBase, window: str, *, safety=(), quality=(), eligible=False):
    """Run the agenda in salience order and emit a trace once the gate settles."""
    if safety:
        result = Review("blocked", ("R1 safety override",), tuple(safety))
    elif quality or not eligible:
        result = Review("review", ("R2 incomplete evidence",),
                        tuple(quality) or ("insufficient confidence",))
    else:
        result = Review("proposed", ("R3 eligibility", "R4 draft"), ())
    kb.assert_fact("expert_disposition", (window, result.disposition),
                   source="expert", status=FactStatus.PROPOSED,
                   metadata={"rules": result.rules, "reasons": result.reasons})
    return result


@dataclass(frozen=True)
class Decision:
    action: str
    utilities: dict[str, float]
    score: float


def candidate_plan(kb: KnowledgeBase, windows):
    goal = frozenset(fact_key("review_accounted", (wid,)) for wid in windows)
    actions = [
        PlanningAction(f"review {wid}", preconditions=frozenset({fact_key("window_exists", (wid,))}),
                       add_effects=frozenset({fact_key("review_accounted", (wid,))}), cost=1)
        for wid in windows
    ]
    return Planner(kb).plan(actions, GoalSpec(positive=goal))


def choose_action(review: Review, *, confidence: float, anomaly: bool, verified: bool,
                  sandbox: bool = False):
    """Sandbox staging is hypothetical. Live proposals require deployment verification."""
    utilities = {"defer": -3.0}
    if review.disposition == "blocked":
        return Decision("defer", utilities, -3.0)
    utilities["ask"] = -0.8
    utilities["review"] = 0.65
    if review.disposition == "proposed" and not anomaly and (verified or sandbox):
        action = "stage_in_simulation" if sandbox and not verified else "stage_draft"
        utilities[action] = 8 * confidence - 12 * (1 - confidence) - .1
    selected = max(utilities, key=utilities.__getitem__)
    return Decision(selected, utilities, utilities[selected])


def log_decision(kb, window, result, revision):
    return kb.assert_fact("review_decision", (window, revision, result.action),
                          status=FactStatus.PROPOSED, source="decision_agent",
                          metadata={"utilities": dict(result.utilities)})
