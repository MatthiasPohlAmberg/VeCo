"""
vision.py
----------
VisionHelper: kapselt optionale Bildklassifikation & Bildbeschreibung.

- Nutzt torchvision, wenn vorhanden
- Optional externe Caption-Module (veco_pic_describe)
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

from PIL import Image
import logging

from .deps import HAS_TORCH, HAS_TORCHVISION, torch, torchvision, transforms


def _try_import_pic_describe() -> Any | None:
    try:
        return importlib.import_module("veco_pic_describe")
    except Exception:
        return None


class VisionHelper:
    """Handle optional torchvision-based classification and external captions."""

    def __init__(self):
        self._vision_cls: Any | None = None
        self._vision_tf: Any | None = None
        self._vision_disabled: bool = not HAS_TORCHVISION
        self.logger = logging.getLogger("veco.vision")

    @property
    def can_classify(self) -> bool:
        """Indicates whether classification is available."""
        return not self._vision_disabled

    @property
    def can_caption(self) -> bool:
        """Indicates whether an external caption module is available."""
        return _try_import_pic_describe() is not None

    def _ensure_model(self) -> None:
        if self._vision_disabled or self._vision_cls is not None:
            return
        if not HAS_TORCHVISION or torchvision is None:
            self._vision_disabled = True
            return

        # 1) Neuer API-Weg mit Weights / Meta
        try:
            weights = torchvision.models.ResNet50_Weights.DEFAULT  # type: ignore[attr-defined]
            model = torchvision.models.resnet50(weights=weights)  # type: ignore[call-arg]
            if HAS_TORCH and torch is not None and torch.cuda.is_available():
                model = model.to("cuda")
            model.eval()
            self._vision_cls = model
            self._vision_tf = weights.transforms()  # type: ignore[assignment]
            self.logger.debug("Loaded ResNet50 (weights API), device=%s", "cuda" if HAS_TORCH and torch is not None and torch.cuda.is_available() else "cpu")
            return
        except Exception:
            pass

        # 2) Legacy Fallback
        try:
            model = torchvision.models.resnet50(pretrained=True)  # type: ignore[call-arg]
            if HAS_TORCH and torch is not None and torch.cuda.is_available():
                model = model.to("cuda")
            model.eval()
            # Fallback-Transforms
            if transforms is None:
                self._vision_disabled = True
                return
            self._vision_cls = model
            self._vision_tf = transforms.Compose(  # type: ignore[call-arg]
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        except Exception as e:
            self._vision_disabled = True
            self.logger.warning("Vision model init failed: %s", e)

    def classify(self, inputfile: str, topk: int = 5) -> Optional[str]:
        self.logger.debug("classify called input=%s topk=%d", inputfile, topk)
        self._ensure_model()
        if self._vision_disabled or self._vision_cls is None or self._vision_tf is None:
            self.logger.debug("classify: model disabled or unavailable")
            return None

        try:
            img = Image.open(inputfile).convert("RGB")
            x = self._vision_tf(img)  # type: ignore[operator]
            if hasattr(x, "unsqueeze"):
                x = x.unsqueeze(0)
            if HAS_TORCH and torch is not None and torch.cuda.is_available():
                x = x.to("cuda")
            with torch.no_grad():  # type: ignore[union-attr]
                logits = self._vision_cls(x)
                probs = torch.softmax(logits, dim=1)[0]  # type: ignore[union-attr]
                k = min(topk, probs.shape[0])
                topv, topi = torch.topk(probs, k=k)  # type: ignore[union-attr]
                try:
                    labels = torchvision.models.ResNet50_Weights.DEFAULT.meta["categories"]  # type: ignore[attr-defined]
                except Exception:
                    labels = [f"class_{i}" for i in range(probs.shape[0])]
                pairs = [
                    f"{labels[int(i)]} ({float(v):.2%})"
                    for v, i in zip(topv, topi)
                ]
                return "Bildklassifikation (Top): " + ", ".join(pairs)
        except Exception as e:
            self.logger.warning("classify failed for %s: %s", inputfile, e)
            return None

    def caption_external(self, inputfile: str, **kwargs: Any) -> Optional[str]:
        mod = _try_import_pic_describe()
        logger = logging.getLogger("veco.vision")
        if mod is None:
            return None
        try:
            if hasattr(mod, "describe") and callable(mod.describe):
                txt = mod.describe(inputfile, **kwargs)
            elif hasattr(mod, "run") and callable(mod.run):
                txt = mod.run(inputfile, **kwargs)
            else:
                return None
            txt = str(txt or "").strip()
            return f"Bildbeschreibung: {txt}" if txt else None
        except Exception as e:
            logger = logging.getLogger("veco.vision")
            logger.warning("External captioning failed: %s", e)
            return None
