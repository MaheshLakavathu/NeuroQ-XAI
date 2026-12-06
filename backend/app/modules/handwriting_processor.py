"""
NeuroQ-XAI: Handwriting Analysis Engine
Module 2: Kinetic and spatial feature extraction from Archimedean spiral and wave drawings
Extracts: Stroke Width Variability, Writing Pressure Proxy, GLCM Texture (Contrast, Energy, Homogeneity, Correlation), and Tremor/Shape Tortuosity.
"""

import numpy as np
from PIL import Image
import io
import base64
from scipy import ndimage
from typing import Dict, Any, Tuple


class HandwritingProcessor:
    """
    Computer Vision processor for analyzing kinematic tremors and pen-stroke anomalies in Parkinsonian handwriting.
    """

    def __init__(self, target_size: Tuple[int, int] = (256, 256)):
        self.target_size = target_size

    def load_image(self, file_bytes: bytes) -> np.ndarray:
        """
        Loads image from bytes and converts to RGB numpy array.
        """
        try:
            img = Image.open(io.BytesIO(file_bytes)).convert('RGB')
            return np.array(img)
        except Exception as e:
            raise ValueError(f"Failed to decode image file. Please provide a valid PNG, JPG, or BMP file. Detail: {e}")

    def preprocess_image(self, img_rgb: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Performs resizing, grayscale conversion, Gaussian smoothing, and Otsu adaptive binarization.
        """
        # Resize using PIL
        pil_img = Image.fromarray(img_rgb).resize(self.target_size, Image.Resampling.LANCZOS)
        resized_rgb = np.array(pil_img)

        # Grayscale: Y = 0.299 R + 0.587 G + 0.114 B
        gray = (0.299 * resized_rgb[:, :, 0] + 0.587 * resized_rgb[:, :, 1] + 0.114 * resized_rgb[:, :, 2]).astype(np.uint8)

        # Gaussian smoothing
        smoothed = ndimage.gaussian_filter(gray.astype(np.float32), sigma=1.0)

        # Otsu thresholding
        hist, bin_edges = np.histogram(smoothed, bins=256, range=(0, 256))
        total_pixels = smoothed.size
        current_max, threshold = 0.0, 128

        sum_total = np.dot(np.arange(256), hist)
        sum_b, weight_b = 0.0, 0.0

        for t in range(256):
            weight_b += hist[t]
            if weight_b == 0:
                continue
            weight_f = total_pixels - weight_b
            if weight_f == 0:
                break

            sum_b += t * hist[t]
            mean_b = sum_b / weight_b
            mean_f = (sum_total - sum_b) / weight_f

            between_var = weight_b * weight_f * ((mean_b - mean_f) ** 2)
            if between_var > current_max:
                current_max = between_var
                threshold = t

        # Invert so ink = 1 (foreground), paper = 0 (background)
        binary = (smoothed < threshold).astype(np.uint8)

        # Skeletonization (morphological thinning proxy via distance ridge)
        dist_map = ndimage.distance_transform_edt(binary)
        skeleton = (dist_map > 0.8) & (dist_map == ndimage.maximum_filter(dist_map, size=3))

        return {
            "resized_rgb": resized_rgb,
            "gray": gray,
            "binary": binary,
            "dist_map": dist_map,
            "skeleton": skeleton.astype(np.uint8)
        }

    def extract_stroke_width(self, dist_map: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """
        Estimates stroke width by sampling the Euclidean Distance Transform along foreground ink pixels.
        Parkinsonian patients exhibit irregular stroke width variation due to muscular rigidity and dyskinesia.
        """
        ink_distances = dist_map[binary == 1]
        if len(ink_distances) == 0:
            return {"stroke_width_mean": 2.0, "stroke_width_std": 0.5, "stroke_width_entropy": 1.2}

        # Stroke diameter ~ 2 * distance to boundary
        diameters = ink_distances * 2.0
        mean_width = float(np.mean(diameters))
        std_width = float(np.std(diameters))
        
        # Stroke width histogram entropy
        hist, _ = np.histogram(diameters, bins=10, density=True)
        hist = hist[hist > 0]
        entropy = -float(np.sum(hist * np.log2(hist + 1e-9)))

        return {
            "stroke_width_mean": round(mean_width, 3),
            "stroke_width_std": round(std_width, 3),
            "stroke_width_entropy": round(entropy, 3)
        }

    def extract_pressure_proxy(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """
        Writing pressure proxy: Optical density and pixel darkness gradient along strokes.
        Parkinson's micrographia and bradykinesia cause severe fluctuations in pen-down pressure.
        """
        ink_intensities = gray[binary == 1]
        if len(ink_intensities) == 0:
            return {"pressure_mean": 0.5, "pressure_std": 0.1, "pressure_gradient": 0.05}

        # Invert so 0 = no pressure, 1 = maximum pressure (black ink)
        pressure = (255.0 - ink_intensities) / 255.0
        pressure_mean = float(np.mean(pressure))
        pressure_std = float(np.std(pressure))

        # Spatial pressure gradient along strokes
        grad_y, grad_x = np.gradient(gray.astype(np.float32))
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        ink_grad = grad_mag[binary == 1]
        pressure_grad_mean = float(np.mean(ink_grad) / 255.0) if len(ink_grad) > 0 else 0.05

        return {
            "pressure_mean": round(pressure_mean, 4),
            "pressure_std": round(pressure_std, 4),
            "pressure_gradient": round(pressure_grad_mean, 4)
        }

    def extract_glcm_texture(self, gray: np.ndarray) -> Dict[str, float]:
        """
        Gray-Level Co-occurrence Matrix (GLCM) texture metrics (Contrast, Energy, Homogeneity, Correlation).
        Captures fine tremor patterns and handwriting paper/stroke texture irregularities.
        """
        # Quantize to 16 levels for efficient robust co-occurrence
        quantized = (gray // 16).astype(np.int32)
        glcm = np.zeros((16, 16), dtype=np.float32)

        # Horizontal adjacent pairs (dx=1, dy=0)
        h, w = quantized.shape
        row_pairs = np.stack([quantized[:, :-1].ravel(), quantized[:, 1:].ravel()], axis=1)
        np.add.at(glcm, (row_pairs[:, 0], row_pairs[:, 1]), 1)

        # Normalize GLCM to joint probability distribution P(i, j)
        total = np.sum(glcm)
        if total > 0:
            glcm /= total

        i_indices, j_indices = np.indices((16, 16))

        # Contrast = sum((i - j)^2 * P(i, j))
        contrast = float(np.sum(((i_indices - j_indices) ** 2) * glcm))

        # Homogeneity = sum(P(i, j) / (1 + (i - j)^2))
        homogeneity = float(np.sum(glcm / (1.0 + (i_indices - j_indices) ** 2)))

        # Energy (Angular Second Moment) = sum(P(i, j)^2)
        energy = float(np.sum(glcm ** 2))

        # Correlation
        mu_i = np.sum(i_indices * glcm)
        mu_j = np.sum(j_indices * glcm)
        sigma_i = np.sqrt(np.sum(((i_indices - mu_i) ** 2) * glcm))
        sigma_j = np.sqrt(np.sum(((j_indices - mu_j) ** 2) * glcm))
        
        if sigma_i * sigma_j > 1e-6:
            correlation = float(np.sum((i_indices - mu_i) * (j_indices - mu_j) * glcm) / (sigma_i * sigma_j))
        else:
            correlation = 1.0

        return {
            "glcm_contrast": round(contrast, 4),
            "glcm_homogeneity": round(homogeneity, 4),
            "glcm_energy": round(energy, 4),
            "glcm_correlation": round(correlation, 4)
        }

    def extract_tremor_and_shape(self, binary: np.ndarray, skeleton: np.ndarray) -> Dict[str, float]:
        """
        Analyzes stroke tortuosity, perimeter-to-area ratio, and tremor high-frequency spatial variation.
        """
        # Stroke area and boundary perimeter
        area = float(np.sum(binary))
        
        # Perimeter using binary morphological gradient
        eroded = ndimage.binary_erosion(binary)
        boundary = binary ^ eroded
        perimeter = float(np.sum(boundary))

        if area > 0:
            compactness = float((perimeter ** 2) / (4 * np.pi * area))
        else:
            compactness = 1.0

        # Tremor spectral entropy along boundary coordinates
        y_coords, x_coords = np.where(boundary > 0)
        if len(x_coords) > 20:
            # Sort coordinates roughly by angle around center of mass
            cx, cy = np.mean(x_coords), np.mean(y_coords)
            angles = np.arctan2(y_coords - cy, x_coords - cx)
            sorted_indices = np.argsort(angles)
            
            radius_signal = np.sqrt((x_coords[sorted_indices] - cx)**2 + (y_coords[sorted_indices] - cy)**2)
            radius_diff = np.diff(radius_signal)
            
            # Tremor irregularity metric (variance of radius changes)
            tremor_index = float(np.std(radius_diff))
            
            # Fast Fourier Transform on radius deviations to assess tremor oscillation frequency
            fft_mag = np.abs(np.fft.rfft(radius_signal - np.mean(radius_signal)))
            fft_prob = fft_mag / (np.sum(fft_mag) + 1e-9)
            spectral_entropy = -float(np.sum(fft_prob * np.log2(fft_prob + 1e-9)))
        else:
            tremor_index = 2.5
            spectral_entropy = 3.8

        return {
            "compactness": round(compactness, 3),
            "tremor_index": round(tremor_index, 3),
            "spectral_entropy": round(spectral_entropy, 3),
            "ink_coverage_ratio": round(area / float(binary.size), 4)
        }

    def numpy_to_base64(self, img_array: np.ndarray) -> str:
        """
        Converts 2D grayscale or 3D RGB numpy array to base64 PNG for UI display.
        """
        if img_array.dtype == np.bool_:
            img_array = (img_array * 255).astype(np.uint8)
        elif img_array.dtype != np.uint8:
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)

        pil_img = Image.fromarray(img_array)
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode('utf-8')

    def process(self, image_bytes: bytes) -> Dict[str, Any]:
        """
        End-to-end handwriting analysis pipeline:
        Image loading -> Preprocessing -> Stroke Width -> Pressure -> GLCM -> Tremor & Shape -> Feature Dict
        """
        raw_rgb = self.load_image(image_bytes)
        preprocessed = self.preprocess_image(raw_rgb)

        stroke_dict = self.extract_stroke_width(preprocessed["dist_map"], preprocessed["binary"])
        pressure_dict = self.extract_pressure_proxy(preprocessed["gray"], preprocessed["binary"])
        glcm_dict = self.extract_glcm_texture(preprocessed["gray"])
        tremor_dict = self.extract_tremor_and_shape(preprocessed["binary"], preprocessed["skeleton"])

        feature_dict = {
            **stroke_dict,
            **pressure_dict,
            **glcm_dict,
            **tremor_dict
        }

        # Ordered vector for fusion (14 features)
        ordered_keys = [
            "stroke_width_mean", "stroke_width_std", "stroke_width_entropy",
            "pressure_mean", "pressure_std", "pressure_gradient",
            "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
            "compactness", "tremor_index", "spectral_entropy", "ink_coverage_ratio"
        ]

        vector = [feature_dict[k] for k in ordered_keys]

        # Generate base64 visualization thumbnails for frontend modal/cards
        thumbnails = {
            "grayscale": self.numpy_to_base64(preprocessed["gray"]),
            "thresholded": self.numpy_to_base64(preprocessed["binary"] * 255),
            "skeleton": self.numpy_to_base64(preprocessed["skeleton"] * 255)
        }

        return {
            "features": feature_dict,
            "vector": vector,
            "thumbnails": thumbnails,
            "dimensions": self.target_size
        }
