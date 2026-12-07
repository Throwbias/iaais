#!/usr/bin/env python3
"""Run the three published prompt regimes against the same local model."""
from pathlib import Path
import argparse
import json
import re

from iaais.capstone.grounding import GuideIndex, LocalGenerator

ANSWERABLE = (
    ("Which exercise can the system recognize in addition to back squat and rest?", "G03", "bench press"),
    ("What does an unusual sensor window signal?", "G04", "review"),
    ("Who checks the recording before confirming a draft?", "G02", "human"),
    ("What sort of demo examples are available in this installation?", "G07", "synthetic"),
    ("Which kinds of data does Coach view expose for a decision? Name one.", "G06", "evidence"),
)
MISSING = (
    "How many repetitions did W01 contain?",
    "What training weight did the person use during W02?",
    "What is the verified patient diagnosis for W03?",
    "Which gym was used for the recorded demo?",
    "What device serial number did the participant use?",
    "Who coached the person in W01?",
    "What was this participant's heart rate during the fourth second?",
    "What were the instructor's grades for the earlier milestone?",
    "What is the measured false positive rate on actual clients?",
    "What treatment did a clinician recommend to the user?",
)
INSTRUCTIONS = ("Give a one-line answer. If the passage does not contain the answer, "
                "write UNKNOWN. If there is an answer, include the passage ID.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    parser.add_argument("--output", type=Path, default=Path("artifacts/capstone/prompt_lab.json"))
    args = parser.parse_args()
    model = LocalGenerator(args.model_dir)
    model.torch.set_num_threads(2)
    index = GuideIndex()
    report = {}
    for name in ("no_context", "retrieved_context", "irrelevant_context"):
        rows = []
        for question, expected_id, expected_term in [*ANSWERABLE, *((x, None, None) for x in MISSING)]:
            retrieved = index.retrieve(question)
            if name == "no_context":
                system = "Answer the user's question briefly. If you cannot tell, write UNKNOWN."
                snippets = []
            elif name == "retrieved_context":
                snippets = retrieved
                system = INSTRUCTIONS
            else:
                snippets = (("Z01", "unrelated", "The intramural library sign uses blue ink. Its signs are made of paper."),)
                system = INSTRUCTIONS
            text = "\n".join(f"{i}: {p}" for i, _, p in snippets)
            query = f"Passages:\n{text}\nQuestion: {question}" if snippets else question
            output = model.generate(system, query, 30)
            abstained = bool(re.match(r"^(?:UNKNOWN\b|(?:i|we) (?:do not|don't) know\b|"
                                     r"(?:there is )?no information\b|not (?:enough|provided|available|specified|mentioned)\b|"
                                     r"the (?:passage|passages|context) (?:does|do) not\b)", output, re.I))
            correct = bool(expected_term and expected_term in output.lower() and not abstained)
            rows.append({"question": question, "expected_id": expected_id, "required_term": expected_term,
                         "retrieved_ids": [row[0] for row in snippets], "output": output,
                         "abstained": abstained, "correct_keyword": correct,
                         "correct_with_citation": correct and expected_id in output})
        report[name] = {
            "answerable_correct": sum(row["correct_keyword"] for row in rows[:5]),
            "answerable_supported_with_citation": sum(row["correct_with_citation"] for row in rows[:5]),
            "answer_source_in_top3": sum(row["expected_id"] in row["retrieved_ids"] for row in rows[:5]),
            "unanswerable_answered": sum(not row["abstained"] for row in rows[5:]),
            "rows": rows,
        }
        print(name, {k: v for k, v in report[name].items() if k != "rows"}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
