"""Vision catalog and review contract. Model weights are loaded explicitly."""
from ..module_contracts import review_distribution
CLASSES = ('BackSquat', 'BenchPress', 'Rest')

def review(probabilities, **kwargs):
    if set(probabilities) != set(CLASSES): raise ValueError('Vision catalog mismatch')
    return review_distribution(probabilities, threshold=.8, **kwargs)
