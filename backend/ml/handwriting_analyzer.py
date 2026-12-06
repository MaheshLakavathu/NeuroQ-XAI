"""Module 2: Handwriting Analysis for Parkinson's Disease Detection.

Performs:
- Image preprocessing (resizing to 256x256, grayscale conversion, Gaussian denoising,
  Otsu thresholding, morphological stroke isolation)
- Feature extraction: Stroke Width, Writing Pressure, Texture Features (GLCM-inspired
  co-occurrence & gradient entropy), Shape Features (tortuosity, Hu moments, contour density)
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import base64
import numpy as np
import cv2
from sklearn.preprocessing import StandardScaler

from backend.config import HANDWRITING_FEATURES


class HandwritingAnalyzer:
    """Extracts motor-control biomarkers from spiral/wave handwriting images."""

    def __init__(self, target_size: Tuple[int, int] = (256, 256)):
        self.target_size = target_size
        self.scaler = StandardScaler()
        self.is_fitted = False

    @staticmethod
    def _encode_png_base64(image: np.ndarray) -> str:
        """Encode a grayscale or BGR OpenCV image to a base64 data URI."""
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            return ""
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def preprocess(self, image_path: Path) -> Dict[str, Any]:
        """Resize, convert to grayscale, denoise, and segment handwriting strokes."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Could not read handwriting image at {image_path}")

        resized = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)

        # Invert binary mask so strokes = 255, background = 0
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((2, 2), np.uint8)
        cleaned_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # Distance transform gives half-stroke width at every foreground pixel
        dist_map = cv2.distanceTransform(cleaned_mask, cv2.DIST_L2, 5)
        dist_vis = cv2.normalize(dist_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        dist_heatmap = cv2.applyColorMap(dist_vis, cv2.COLORMAP_PINK)

        return {
            "resized_bgr": resized,
            "gray": gray,
            "denoised": denoised,
            "binary_mask": cleaned_mask,
            "dist_map": dist_map,
            "previews": {
                "original": self._encode_png_base64(resized),
                "grayscale": self._encode_png_base64(gray),
                "thresholded": self._encode_png_base64(cleaned_mask),
                "stroke_width_map": self._encode_png_base64(dist_heatmap),
            },
        }

    @staticmethod
    def _compute_glcm_features(gray: np.ndarray, levels: int = 16) -> Tuple[float, float, float]:
        """Compute lightweight horizontal GLCM contrast, homogeneity, and energy."""
        quantized = (gray.astype(np.float32) / 256.0 * levels).astype(np.int32)
        quantized = np.clip(quantized, 0, levels - 1)
        left = quantized[:, :-1].ravel()
        right = quantized[:, 1:].ravel()

        glcm = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(glcm, (left, right), 1.0)
        glcm += glcm.T
        total = glcm.sum()
        if total > 0:
            glcm /= total

        i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
        contrast = float(np.sum(glcm * ((i_idx - j_idx) ** 2)))
        homogeneity = float(np.sum(glcm / (1.0 + np.abs(i_idx - j_idx))))
        energy = float(np.sqrt(np.sum(glcm ** 2)))
        return contrast, homogeneity, energy

    def extract_features(self, prep: Dict[str, Any]) -> Dict[str, float]:
        """Compute stroke width, pressure, texture, and shape descriptors."""
        gray = prep["gray"]
        mask = prep["binary_mask"]
        dist_map = prep["dist_map"]

        fg_pixels = mask > 0
        if np.any(fg_pixels):
            stroke_widths = dist_map[fg_pixels] * 2.0
            sw_mean = float(np.mean(stroke_widths))
            sw_std = float(np.std(stroke_widths))

            # Darker ink corresponds to higher writing pressure
            inv_ink = (255.0 - gray[fg_pixels].astype(np.float32)) / 255.0
            pressure_mean = float(np.mean(inv_ink))
            pressure_std = float(np.std(inv_ink))
        else:
            sw_mean, sw_std, pressure_mean, pressure_std = 2.0, 0.5, 0.5, 0.1

        # Texture features
        contrast, homogeneity, energy = self._compute_glcm_features(gray)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        hist, _ = np.histogram(grad_mag.ravel(), bins=32, range=(0, float(np.max(grad_mag) + 1e-5)), density=True)
        hist = hist[hist > 0]
        grad_entropy = float(-np.sum(hist * np.log2(hist + 1e-12)))

        # Shape features: contours, tortuosity, and Hu moments
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            perimeter = float(cv2.arcLength(largest, False))
            x, y, w, h = cv2.boundingRect(largest)
            diag = float(np.hypot(w, h)) + 1e-6
            # Tortuosity / irregularity ratio
            hull = cv2.convexHull(largest)
            hull_perim = float(cv2.arcLength(hull, True)) + 1e-6
            tortuosity = float(np.clip(perimeter / hull_perim, 1.0, 5.0))
            contour_density = float(np.sum(fg_pixels) / (mask.shape[0] * mask.shape[1]))
            _ = diag
        else:
            tortuosity = 1.0
            contour_density = 0.05

        moments = cv2.moments(mask)
        hu = cv2.HuMoments(moments).flatten()
        hu1 = float(np.abs(hu[0])) if len(hu) > 0 else 0.2
        hu2 = float(np.abs(hu[1])) if len(hu) > 1 else 0.04

        return {
            "hw_stroke_width_mean": round(sw_mean, 4),
            "hw_stroke_width_std": round(sw_std, 4),
            "hw_writing_pressure_mean": round(pressure_mean, 4),
            "hw_writing_pressure_std": round(pressure_std, 4),
            "hw_texture_contrast": round(contrast, 4),
            "hw_texture_homogeneity": round(homogeneity, 4),
            "hw_texture_energy": round(energy, 4),
            "hw_gradient_entropy": round(grad_entropy, 4),
            "hw_shape_tortuosity": round(tortuosity, 4),
            "hw_hu_moment_1": round(hu1, 6),
            "hw_hu_moment_2": round(hu2, 6),
            "hw_contour_density": round(contour_density, 5),
        }

    def analyze(self, image_path: Path) -> Dict[str, Any]:
        """Run full handwriting preprocessing and feature extraction."""
        prep = self.preprocess(image_path)
        features = self.extract_features(prep)
        vec = np.array([features[k] for k in HANDWRITING_FEATURES], dtype=np.float64)

        if self.is_fitted:
            norm_vec = self.scaler.transform(vec.reshape(1, -1))[0]
        else:
            norm_vec = (vec - np.mean(vec)) / (np.std(vec) + 1e-8)

        return {
            "modality": "Handwriting",
            "preprocessing": {
                "resized_shape": f"{self.target_size[0]}x{self.target_size[1]}",
                "color_space": "Grayscale (Luma)",
                "denoise": "Gaussian Blur (3x3) + Otsu Binary Segmentation",
                "morphological_ops": "2x2 Opening + Euclidean Distance Transform",
            },
            "features": features,
            "normalized_features": {
                k: round(float(v), 4) for k, v in zip(HANDWRITING_FEATURES, norm_vec)
            },
            "previews": prep["previews"],
        }

    def fit_scaler(self, X_hw: np.ndarray) -> None:
        self.scaler.fit(X_hw)
        self.is_fitted = True

    def transform(self, X_hw: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            self.fit_scaler(X_hw)
        return self.scaler.transform(X_hw)
