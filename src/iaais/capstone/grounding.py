"""Versioned retrieval and verified, presentation-only language generation."""
from dataclasses import dataclass
from functools import lru_cache
import os
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
SYSTEM_PROMPT = (
    "Answer the question briefly using the workout evidence. "
    "Keep any exercise labels, numbers, and review reasons exactly as stated in the evidence. "
    "Classifier confidence measures the label score only. Do not assess technique or safety. "
    "A window in the review queue has no exercise prediction unless its own classifier evidence is supplied. "
    "If the evidence does not answer the question, say you cannot tell."
)
UNVERIFIED = "I can’t verify that from the workout record. Check the recording or confirm it manually."
UNSUPPORTED_ASSESSMENT = re.compile(
    r"\b(?:unsafe|safe(?:ly|ty)?|technique|injur\w*|(?:good|proper|correct) form|"
    r"well[- ]trained|high[- ]quality|risk[- ]free)\b", re.I
)
WINDOW_ID = re.compile(r"\bW\d+\b", re.I)

# One curated paragraph per chunk; stable IDs are used in the review interface.
GUIDE = (
    ("G01", "review", "Review uncertain movement when confidence is low or signal quality fails."),
    ("G02", "confirmation", "Confirm a specific draft only after a human checks the recording."),
    ("G03", "scope", "Workout labels cover back squat, bench press and rest. No coaching or diagnosis."),
    ("G04", "anomaly", "An unusual sensor window is a review signal, not an exercise label."),
    ("G05", "uncertainty", "Confidence is the classifier score for a label. It does not certify technique."),
    ("G06", "trace", "Coach view includes evidence IDs, decision rules and classifier uncertainty."),
    ("G07", "data", "Only public synthetic demo examples are available in this installation."),
    ("G08", "count", "The fixture provides no confirmed repetition or set counts."),
    ("G09", "vision", "A synthetic image probe is a diagnostic suggestion. It cannot confirm a sensor label."),
)


class GuideIndex:
    def __init__(self):
        self.embedding = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.embedding.fit_transform([f"{topic} {text}" for _, topic, text in GUIDE])

    def retrieve(self, text, top_k=3):
        scores = (self.embedding.transform([text]) @ self.matrix.T).toarray()[0]
        rank = sorted(range(len(GUIDE)), key=lambda i: (-scores[i], GUIDE[i][0]))
        return tuple(GUIDE[i] for i in rank[:top_k] if scores[i] > 0)


@dataclass(frozen=True)
class Evidence:
    id: str
    client: str
    coach: str


class LocalGenerator:
    """Generate a read-only explanation from the current workout evidence."""
    def __init__(self, model_dir: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not Path(model_dir).is_dir():
            raise FileNotFoundError("Configured local model directory does not exist")
        self.torch = torch
        torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True)
        self.model.eval()

    def _inputs(self, system, user):
        chat = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.tokenizer.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            return_dict=True)

    def generate(self, system, user, max_new_tokens=50):
        inputs = self._inputs(system, user)
        with self.torch.inference_mode():
            tokens = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                         do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(tokens[0, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()

@lru_cache(maxsize=1)
def configured_generator():
    location = os.environ.get("IAAIS_LOCAL_MODEL_DIR")
    return LocalGenerator(location) if location else None


def synthesize(evidence, guide, role, revision, generator, *, question, window=None):
    if not evidence:
        return UNVERIFIED, "no_verified_evidence", ()
    texts = {item.id: item.client if role == "Client" else item.coach for item in evidence}
    source_ids = tuple(texts)
    source_text = "\n\n".join(f"{line} [{key}]" for key, line in texts.items())
    if generator is None:
        return source_text, "template_model_unavailable", source_ids

    policy = "\n".join(line for _, _, line in guide)
    context = (
        f"Response detail: {role}\nRecord revision: {revision}\n"
        f"Workout evidence:\n{source_text}\n\nPolicy background:\n{policy}\n\n"
        f"Question: {question}\nAnswer:"
    )
    try:
        explanation = generator.generate(SYSTEM_PROMPT, context, max_new_tokens=90)
    except (OSError, RuntimeError, ValueError, KeyError):
        return source_text, "template_model_error", source_ids

    explanation = re.sub(r"\s+The answer is:\s*$", "", explanation).strip()
    number_pattern = r"(?<![\w.])\d+(?:\.\d+)?%?"
    source_numbers = set(re.findall(number_pattern, source_text))
    answer_numbers = set(re.findall(number_pattern, explanation))
    references = re.findall(r"\[([^\[\]]+)\]", explanation)
    # The full queue is rendered in the evidence. A selected-window explanation
    # can discuss only that window, even when the queue names other windows.
    other_window = window is not None and any(
        name.upper() != window for name in WINDOW_ID.findall(explanation)
    )
    if (not explanation or not answer_numbers <= source_numbers
            or any(key not in texts for key in references)
            or UNSUPPORTED_ASSESSMENT.search(explanation) or other_window):
        return source_text, "template_candidate_rejected", source_ids
    return (
        f"**Model explanation**\n\n{explanation}\n\n**Workout evidence**\n\n{source_text}",
        "model_explanation",
        source_ids,
    )
