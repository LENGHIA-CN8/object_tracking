from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np

from src.trackers.base import BBox, clip_bbox, crop_bbox


class SiamFCTracker:
    """SiamFC-style tracker with optional TorchScript pretrained model.

    Supported weights:
        - TorchScript .pt model with signature shown below.
        - Training checkpoint .pth produced by src.train_siamfc.

    Expected model signature:
        model(exemplar: Tensor[1,3,H,W], search: Tensor[1,3,H,W]) -> response Tensor

    If no model is provided, it falls back to normalized template matching so the
    project pipeline remains runnable before downloading weights.
    """

    name = "siamfc"

    def __init__(self, weights: str | Path | None = None, search_scale: float = 2.5):
        self.weights = Path(weights) if weights else None
        self.search_scale = search_scale
        self.template: np.ndarray | None = None
        self.bbox: BBox | None = None
        self.model = None
        self.device = "cpu"
        if self.weights and self.weights.exists():
            self._load_model(self.weights)

    @property
    def using_pretrained(self) -> bool:
        return self.model is not None

    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        self.bbox = clip_bbox(bbox, frame.shape[1], frame.shape[0])
        self.template = crop_bbox(frame, self.bbox)

    def update(self, frame: np.ndarray) -> BBox:
        if self.template is None or self.bbox is None:
            raise RuntimeError("Tracker must be initialized before update().")
        if self.model is not None:
            return self._update_torchscript(frame)
        return self._update_match_template(frame)

    def _load_model(self, weights: Path) -> None:
        import torch

        self.device = "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        if weights.suffix in {".pth", ".tar"} or weights.name.endswith(".pth.tar"):
            from src.models.siamfc import load_siamfc_checkpoint

            self.model = load_siamfc_checkpoint(str(weights), map_location=self.device).to(self.device)
        else:
            self.model = torch.jit.load(str(weights), map_location=self.device)
        self.model.eval()

    def _search_window(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        assert self.bbox is not None
        x, y, w, h = self.bbox
        cx, cy = x + w / 2.0, y + h / 2.0
        sw = max(w * self.search_scale, w + 2)
        sh = max(h * self.search_scale, h + 2)
        sx = int(round(cx - sw / 2.0))
        sy = int(round(cy - sh / 2.0))
        sx2 = int(round(cx + sw / 2.0))
        sy2 = int(round(cy + sh / 2.0))
        sx = max(0, sx)
        sy = max(0, sy)
        sx2 = min(frame.shape[1], max(sx + 1, sx2))
        sy2 = min(frame.shape[0], max(sy + 1, sy2))
        return frame[sy:sy2, sx:sx2], (sx, sy)

    def _update_match_template(self, frame: np.ndarray) -> BBox:
        assert self.template is not None and self.bbox is not None
        search, (sx, sy) = self._search_window(frame)
        template = self.template
        if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
            return self.bbox
        response = cv.matchTemplate(search, template, cv.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv.minMaxLoc(response)
        x = sx + max_loc[0]
        y = sy + max_loc[1]
        _, _, w, h = self.bbox
        self.bbox = clip_bbox((x, y, w, h), frame.shape[1], frame.shape[0])
        alpha = 0.03
        new_crop = crop_bbox(frame, self.bbox)
        if new_crop.shape == self.template.shape:
            self.template = cv.addWeighted(self.template, 1.0 - alpha, new_crop, alpha, 0)
        return self.bbox

    def _update_torchscript(self, frame: np.ndarray) -> BBox:
        import torch

        assert self.template is not None and self.bbox is not None and self.model is not None
        search, (sx, sy) = self._search_window(frame)
        exemplar = _to_tensor(cv.resize(self.template, (127, 127))).to(self.device)
        search_tensor = _to_tensor(cv.resize(search, (255, 255))).to(self.device)
        with torch.no_grad():
            response = self.model(exemplar, search_tensor)
        response_np = response.detach().cpu().float().numpy().squeeze()
        max_y, max_x = np.unravel_index(np.argmax(response_np), response_np.shape)
        rel_x = max_x / max(1, response_np.shape[1] - 1)
        rel_y = max_y / max(1, response_np.shape[0] - 1)
        x = sx + rel_x * max(1, search.shape[1] - self.bbox[2])
        y = sy + rel_y * max(1, search.shape[0] - self.bbox[3])
        self.bbox = clip_bbox((x, y, self.bbox[2], self.bbox[3]), frame.shape[1], frame.shape[0])
        return self.bbox


def _to_tensor(image: np.ndarray):
    import torch

    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    return tensor
