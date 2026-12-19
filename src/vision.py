"""Image quality and embeddings."""

from __future__ import annotations

import numpy as np
from PIL import Image

import config as cfg

_DINO = None
_PROC = None
_DEVICE = None
_DINO_FAILED = False
_RESNET = None


def quality(path: str) -> float:
    import cv2

    im = cv2.imread(path)
    if im is None:
        return 0.0
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 128.0)
    q = np.clip(blur / 150.0, 0, 1) * 0.6 + (1 - abs(brightness - 0.5) * 2) * 0.2 + np.clip(contrast, 0, 1) * 0.2
    return float(np.clip(q, 0, 1))


def animal_found_heuristic(path: str) -> bool:
    """Cheap presence check: empty frames are usually low-contrast night scenes."""
    q = quality(path)
    import cv2

    im = cv2.imread(path)
    if im is None:
        return False
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return bool(q > 0.18 and gray.std() > 18)


def _try_dino():
    global _DINO, _PROC, _DEVICE, _DINO_FAILED
    if _DINO_FAILED or not cfg.USE_PRETRAINED:
        return None
    if _DINO is not None:
        return _DINO
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        _PROC = AutoImageProcessor.from_pretrained(cfg.DINO_ID)
        _DINO = AutoModel.from_pretrained(cfg.DINO_ID).to(_DEVICE).eval()
        return _DINO
    except Exception as exc:  # noqa: BLE001
        print(f"DINOv2 unavailable, using ResNet features: {exc}")
        _DINO_FAILED = True
        return None


def _resnet_embed(image: Image.Image) -> np.ndarray:
    global _RESNET, _DEVICE
    import torch
    from torchvision import models, transforms

    if _RESNET is None:
        _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        weights = models.ResNet18_Weights.DEFAULT
        net = models.resnet18(weights=weights)
        net.fc = torch.nn.Identity()
        _RESNET = net.to(_DEVICE).eval()
        _RESNET._tfm = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
            ]
        )
    tensor = _RESNET._tfm(image).unsqueeze(0).to(_DEVICE)
    with torch.no_grad():
        feat = _RESNET(tensor).squeeze(0)
        feat = torch.nn.functional.normalize(feat, dim=-1)
    return feat.cpu().numpy().astype(np.float32)


def embed_image(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    w, h = image.size
    crops = [
        image,
        image.crop((0, 0, int(w * 0.7), int(h * 0.7))),
        image.crop((int(w * 0.3), int(h * 0.3), w, h)),
    ]
    model = _try_dino()
    if model is None:
        feats = [_resnet_embed(c) for c in crops]
        pooled = np.mean(feats, axis=0)
        return (pooled / (np.linalg.norm(pooled) + 1e-9)).astype(np.float32)

    import torch

    inputs = _PROC(images=crops, return_tensors="pt")
    inputs = {k: v.to(_DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state[:, 0]
        hidden = torch.nn.functional.normalize(hidden, dim=-1).mean(0)
        hidden = torch.nn.functional.normalize(hidden, dim=-1)
    return hidden.cpu().numpy().astype(np.float32)
