from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from model import UNetSmall


@dataclass
class DetectionResult:
    weather: str
    confidence: float
    mask: np.ndarray
    overlay: np.ndarray
    lane_pixel_ratio: float
    used_ai_model: bool


class WeatherClassifier:
    """
    Lightweight weather-condition estimator.
    It is used to select preprocessing, not as a safety-critical classifier.
    """

    @staticmethod
    def classify(image_bgr: np.ndarray) -> str:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        brightness = float(gray.mean())
        contrast = float(gray.std())
        saturation = float(hsv[:, :, 1].mean())

        # Bright, low-contrast scenes commonly indicate haze/fog.
        if brightness > 145 and contrast < 42 and saturation < 70:
            return "foggy"

        # Dark scenes are treated as night/low-light.
        if brightness < 70:
            return "night"

        # Rain often produces low saturation, moderate darkness and many highlights.
        highlights = float((gray > 220).mean())
        if saturation < 75 and brightness < 135 and highlights > 0.015:
            return "rainy"

        return "clear"


class WeatherPreprocessor:
    @staticmethod
    def apply(image_bgr: np.ndarray, weather: str) -> np.ndarray:
        if weather == "foggy":
            return WeatherPreprocessor._dehaze_clahe(image_bgr)
        if weather == "night":
            return WeatherPreprocessor._gamma_and_clahe(image_bgr, gamma=0.55)
        if weather == "rainy":
            return WeatherPreprocessor._rain_enhance(image_bgr)
        return WeatherPreprocessor._clear_enhance(image_bgr)

    @staticmethod
    def _clear_enhance(image: np.ndarray) -> np.ndarray:
        return cv2.detailEnhance(image, sigma_s=10, sigma_r=0.15)

    @staticmethod
    def _dehaze_clahe(image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
        merged = cv2.merge((l, a, b))
        result = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return cv2.convertScaleAbs(result, alpha=1.12, beta=-8)

    @staticmethod
    def _gamma_and_clahe(image: np.ndarray, gamma: float) -> np.ndarray:
        inv_gamma = 1.0 / max(gamma, 1e-6)
        table = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]
        ).astype("uint8")
        corrected = cv2.LUT(image, table)

        lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _rain_enhance(image: np.ndarray) -> np.ndarray:
        denoised = cv2.bilateralFilter(image, 7, 45, 45)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


class LaneMarkingAgent:
    def __init__(
        self,
        weights_path: Optional[str] = "weights/lane_unet.pt",
        input_size: Tuple[int, int] = (512, 288),
        threshold: float = 0.50,
    ):
        self.input_size = input_size
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = UNetSmall().to(self.device)
        self.model.eval()
        self.has_weights = False

        if weights_path and Path(weights_path).exists():
            checkpoint = torch.load(weights_path, map_location=self.device)
            state = checkpoint.get("model_state_dict", checkpoint)
            self.model.load_state_dict(state)
            self.has_weights = True

    def detect(self, image_bgr: np.ndarray) -> DetectionResult:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")

        weather = WeatherClassifier.classify(image_bgr)
        enhanced = WeatherPreprocessor.apply(image_bgr, weather)

        if self.has_weights:
            mask, confidence = self._ai_segment(enhanced)
            used_ai = True
        else:
            mask, confidence = self._classical_fallback(enhanced)
            used_ai = False

        mask = self._postprocess(mask)
        overlay = self._make_overlay(image_bgr, mask)
        ratio = float((mask > 0).mean())

        return DetectionResult(
            weather=weather,
            confidence=confidence,
            mask=mask,
            overlay=overlay,
            lane_pixel_ratio=ratio,
            used_ai_model=used_ai,
        )

    def _ai_segment(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        original_h, original_w = image_bgr.shape[:2]
        resized = cv2.resize(image_bgr, self.input_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

        confidence = float(probability[probability >= self.threshold].mean()) \
            if np.any(probability >= self.threshold) else float(probability.max())

        mask = (probability >= self.threshold).astype(np.uint8) * 255
        mask = cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        return mask, confidence

    @staticmethod
    def _road_roi(height: int, width: int) -> np.ndarray:
        roi = np.zeros((height, width), dtype=np.uint8)
        polygon = np.array(
            [[
                (int(0.05 * width), height),
                (int(0.40 * width), int(0.52 * height)),
                (int(0.60 * width), int(0.52 * height)),
                (int(0.95 * width), height),
            ]],
            dtype=np.int32,
        )
        cv2.fillPoly(roi, polygon, 255)
        return roi

    def _classical_fallback(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Works without trained weights. It is only a fallback demonstration;
        trained U-Net weights are required for genuine AI segmentation.
        """
        h, w = image_bgr.shape[:2]
        hls = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        # White and yellow road-paint candidates.
        white = cv2.inRange(hls, np.array([0, 145, 0]), np.array([255, 255, 120]))
        yellow = cv2.inRange(hsv, np.array([12, 55, 90]), np.array([42, 255, 255]))
        color_mask = cv2.bitwise_or(white, yellow)

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 160)
        combined = cv2.bitwise_and(color_mask, cv2.dilate(edges, np.ones((3, 3), np.uint8)))

        roi = self._road_roi(h, w)
        mask = cv2.bitwise_and(combined, roi)
        density = float((mask > 0).sum() / max((roi > 0).sum(), 1))
        confidence = min(0.80, 0.25 + density * 12.0)
        return mask, confidence

    @staticmethod
    def _postprocess(mask: np.ndarray) -> np.ndarray:
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        clean = np.zeros_like(mask)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] >= 45:
                clean[labels == label] = 255
        return clean

    @staticmethod
    def _make_overlay(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        overlay = image_bgr.copy()
        lane_layer = np.zeros_like(image_bgr)
        lane_layer[mask > 0] = (0, 255, 0)
        overlay = cv2.addWeighted(overlay, 1.0, lane_layer, 0.55, 0)
        return overlay
