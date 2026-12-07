import unittest
from iaais.module_contracts import review_distribution, validate_sensor_profile
from iaais.language import LanguageRouter, REQUIRED
from iaais.vision import review

class Contracts(unittest.TestCase):
    def test_nan_and_unnormalized_rejected(self):
        for p in ({'a':float('nan')}, {'a':.8,'b':.8}):
            with self.assertRaises(ValueError): review_distribution(p)
    def test_no_automatic_approval(self):
        self.assertFalse(review({'BackSquat':.99,'BenchPress':.005,'Rest':.005}).eligible_for_draft)
    def test_high_confidence_quality_veto(self):
        self.assertFalse(review_distribution({'a':.99,'b':.01},calibrated=True,validated=True,quality_flags=['blur']).eligible_for_draft)
    def test_pass_remains_proposed(self):
        self.assertEqual(review_distribution({'a':.99,'b':.01},calibrated=True,validated=True).status,'PROPOSED')
    def test_native_sampling(self):
        self.assertEqual(validate_sensor_profile(sample_rate_hz=12.5,native_rate_hz=12.5),50)
        with self.assertRaises(ValueError): validate_sensor_profile(sample_rate_hz=50,native_rate_hz=12.5)
    def test_confirmation_never_executes_handler(self):
        router=LanguageRouter({'confirm_activity':lambda _:self.fail('must not execute')},authorize=lambda *a:True,validate_entities=lambda *a:True)
        scores=dict.fromkeys(REQUIRED,.01);scores['confirm_activity']=.99
        self.assertEqual(router.route(scores,{'window_id':'w','proposed_label':'squat'},calibrated=True,request_id='r')['status'],'CONFIRMATION_REQUIRED')
    def test_permissions_block_handler(self):
        router=LanguageRouter({'retrieve_session':lambda _:self.fail('must not execute')},authorize=lambda *a:False,validate_entities=lambda *a:True)
        scores=dict.fromkeys(REQUIRED,.01);scores['retrieve_session']=.99
        self.assertEqual(router.route(scores,{'session_id':'s'},calibrated=True,request_id='r')['status'],'DENIED')
    def test_ambiguous_intents(self):
        router=LanguageRouter({},authorize=lambda *a:True,validate_entities=lambda *a:True)
        self.assertEqual(router.route(dict.fromkeys(REQUIRED,.9),{},calibrated=True,request_id='r')['status'],'CLARIFICATION_REQUIRED')
