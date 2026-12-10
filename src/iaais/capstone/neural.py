"""Optional offline neural paths. Their synthetic outputs remain diagnostic."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .demo_data import LABELS, RATE, fixture
from iaais.neural_perception import validate_sensor_profile


@lru_cache(maxsize=1)
def sensor_encoder():
    import torch
    from iaais.neural_perception.network import SensorTrainingModel

    torch.set_num_threads(2)
    rows = fixture()["train"]
    signals = np.stack([row.signal for row in rows]).astype(np.float32)
    center = signals.mean(axis=(0, 1))
    scale = signals.std(axis=(0, 1)).clip(.001)
    x = torch.from_numpy((signals - center) / scale)
    y = torch.tensor([LABELS.index(row.label) for row in rows])
    with torch.random.fork_rng():
        torch.manual_seed(5350)
        model = SensorTrainingModel(len(LABELS))
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        for _ in range(3):
            for ids in torch.randperm(len(x)).split(32):
                loss = torch.nn.functional.cross_entropy(model(x[ids]), y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
    return model.eval(), center, scale


def sensor_probe(signal):
    import torch

    validate_sensor_profile(sample_rate_hz=RATE, native_rate_hz=RATE, duration_s=4)
    model, center, scale = sensor_encoder()
    sample = (signal[None, ...].astype(np.float32) - center) / scale
    with torch.inference_mode():
        embedding = model.encoder(torch.from_numpy(sample))[0]
    return len(embedding), float(embedding.norm())


def _pose(label, seed):
    """Draw a public, synthetic stick-figure pose with jittered placement."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    variant = {
        "BackSquat": [(29, 19), (34, 40), (43, 50), (35, 58), (27, 58)],
        "BenchPress": [(18, 41), (31, 45), (49, 45), (53, 53), (52, 57)],
        "Rest": [(36, 15), (36, 31), (36, 45), (34, 53), (35, 59)],
    }[label]
    dx, dy = (int(i) for i in rng.integers(-5, 6, size=2))
    points = [(x + dx, y + dy) for x, y in variant]
    image = Image.new("RGB", (72, 72), "#f3efe5")
    draw = ImageDraw.Draw(image)
    x, y = points[0]
    draw.ellipse((x-4, y-4, x+4, y+4), fill="#233746")
    draw.line(points, width=3, fill="#233746")
    x, y = points[1]
    if label == "BackSquat":
        draw.line((x-19, y-14, x+19, y-14), width=4, fill="#695399")
        draw.line((x-8, y-14, x, y, x+9, y-14), width=2, fill="#233746")
    elif label == "BenchPress":
        draw.line((x-18, y+5, x+21, y+5), width=4, fill="#695399")
        draw.line((x, y, x, y-17), width=3, fill="#233746")
        draw.line((x-17, y-17, x+15, y-17), width=4, fill="#695399")
    else:
        draw.line((x-6, y+13, x, y-7, x+6, y+13), width=2, fill="#233746")
    return image


@lru_cache(maxsize=1)
def vision_encoder():
    import torch
    from torchvision.models import EfficientNet_B0_Weights
    from iaais.vision.network import VisionNetwork
    from sklearn.linear_model import LogisticRegression

    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    filename = Path(weights.url).name
    if not (Path(torch.hub.get_dir()) / "checkpoints" / filename).is_file():
        raise FileNotFoundError("Optional frozen EfficientNet weights are unavailable")
    torch.set_num_threads(2)
    with torch.random.fork_rng():
        torch.manual_seed(5350)
        vision = VisionNetwork(pretrained=True).eval()
    transform = weights.transforms()
    targets = [label for label in LABELS for _ in range(12)]
    tensor = torch.stack([transform(_pose(label, i)) for i, label in enumerate(targets)])
    with torch.inference_mode():
        matrix = torch.cat([vision.model.avgpool(vision.model.features(batch)).flatten(1)
                            for batch in tensor.split(12)]).numpy()
    head = LogisticRegression(random_state=5350, max_iter=300).fit(matrix, targets)
    return vision, transform, head


def demo_frame(window):
    """Independent toy images assigned to demo windows at fixture design time."""
    poses = {"W01": "BackSquat", "W02": "BenchPress", "W03": "Rest"}
    return _pose(poses[window], 997)


def vision_probe(image):
    import torch
    from iaais.vision import review

    vision, transform, head = vision_encoder()
    with torch.inference_mode():
        tensor = transform(image).unsqueeze(0)
        vector = vision.model.avgpool(vision.model.features(tensor)).flatten(1)
    probabilities = head.predict_proba(vector.numpy())[0]
    return review(dict(zip(head.classes_, map(float, probabilities))),
                  calibrated=False, validated=False)
