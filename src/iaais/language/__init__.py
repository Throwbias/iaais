"""Validate model-produced intent candidates before invoking application handlers.

This router does not claim to extract language or resolve user identity.
"""
from math import isfinite

REQUIRED = {
 'retrieve_session': ('session_id',),
 'recognize_activity': ('session_id', 'start_s', 'end_s'),
 'review_anomalies': ('session_id',),
 'explain_uncertainty': ('window_id',),
 'plan_review': ('session_id',),
 'confirm_activity': ('window_id', 'proposed_label'),
}

class LanguageRouter:
    def __init__(self, handlers, *, authorize, validate_entities):
        self.handlers = dict(handlers)
        self.authorize = authorize
        self.validate_entities = validate_entities

    def route(self, scores, entities, *, calibrated=False, request_id):
        if not request_id: raise ValueError('request_id required')
        draft = {'request_id': request_id, 'entities': dict(entities)}
        if set(scores) != set(REQUIRED) or any(not isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
            raise ValueError('Expected all six intent scores in [0,1]')
        ordered = sorted(scores, key=scores.get, reverse=True)
        intent = ordered[0]
        draft.update(intent=intent, confidence=scores[intent])
        if not calibrated or scores[intent] < .8 or scores[intent] - scores[ordered[1]] < .15:
            return dict(draft, status='CLARIFICATION_REQUIRED', reason='ambiguous_or_uncalibrated_intent')
        return self._dispatch(intent, entities, draft)

    def route_explicit(self, intent, entities, *, request_id):
        """Dispatch a deterministic grammar match without claiming a model probability."""
        if intent not in REQUIRED or not request_id:
            raise ValueError('Expected a supported explicit intent and request ID')
        draft = {'intent': intent, 'request_id': request_id,
                 'entities': dict(entities), 'confidence': None}
        return self._dispatch(intent, entities, draft)

    def _dispatch(self, intent, entities, draft):
        missing = [f for f in REQUIRED[intent] if entities.get(f) is None]
        if missing: return dict(draft, status='CLARIFICATION_REQUIRED', missing_fields=missing)
        if intent == 'recognize_activity':
            a,b = entities['start_s'],entities['end_s']
            if not isinstance(a,(int,float)) or not isinstance(b,(int,float)) or not isfinite(a) or not isfinite(b) or a < 0 or b <= a:
                return dict(draft,status='CLARIFICATION_REQUIRED',reason='invalid_interval')
        if not self.authorize(intent, entities): return dict(draft,status='DENIED')
        if not self.validate_entities(intent, entities): return dict(draft,status='CLARIFICATION_REQUIRED',reason='unresolved_entities')
        if intent == 'confirm_activity':
            return dict(draft,status='CONFIRMATION_REQUIRED',action='request_confirmation')
        handler = self.handlers.get(intent)
        if handler is None: return dict(draft,status='UNAVAILABLE',reason='module_not_connected')
        try: result = handler(dict(entities))
        except Exception:
            return dict(draft,status='FAILED',reason='module_execution_failed')
        return dict(draft,status='COMPLETED',result=result)
