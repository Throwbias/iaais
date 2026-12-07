#!/usr/bin/env python3
"""Provision the optional local model files for the demo."""
from argparse import ArgumentParser
from pathlib import Path

from huggingface_hub import snapshot_download
from torchvision.models import EfficientNet_B0_Weights
import torch

from iaais.capstone.grounding import MODEL, MODEL_REVISION


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/smollm2"))
    args = parser.parse_args()
    snapshot_download(
        MODEL, revision=MODEL_REVISION, local_dir=args.model_dir,
        allow_patterns=["config.json", "generation_config.json", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json", "model.safetensors"],
    )
    torch.hub.load_state_dict_from_url(EfficientNet_B0_Weights.IMAGENET1K_V1.url,
                                      check_hash=True)


if __name__ == "__main__":
    main()
