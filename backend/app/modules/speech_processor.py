"""
NeuroQ-XAI: Speech Analysis Engine
Module 1: Acoustic signal preprocessing, noise filtering, and biomarker feature extraction
Extracts: MFCCs, Jitter (local, rap, ppq5), Shimmer (local, apq3, apq5), Fundamental Frequency (F0), and Harmonic-to-Noise Ratio (HNR).
"""

import numpy as np
import scipy.io.wavfile as wavfile
from scipy import signal
from scipy.fftpack import dct
import io
from typing import Dict, Any, Tuple, Optional


class SpeechProcessor:
    """
    Biomedical acoustic processor tailored for Parkinson's dysphonic voice markers.
    """

    def __init__(self, target_sr: int = 16000):
        self.target_sr = target_sr

    def load_audio(self, file_bytes: bytes) -> Tuple[np.ndarray, int]:
        """
        Loads audio from bytes, handles mono conversion, and normalizes amplitude.
        """
        try:
            # First try standard scipy wavfile
            buffer = io.BytesIO(file_bytes)
            sr, audio = wavfile.read(buffer)
        except Exception:
            # Fallback: try soundfile if installed
            try:
                import soundfile as sf
                buffer = io.BytesIO(file_bytes)
                audio, sr = sf.read(buffer)
            except Exception as e:
                raise ValueError(f"Unable to decode audio format. Please provide a standard 16-bit PCM .wav file. Detail: {e}")

        # Convert stereo to mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Normalize to float in [-1.0, 1.0]
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        elif audio.dtype == np.uint8:
            audio = (audio.astype(np.float32) - 128.0) / 128.0
        else:
            audio = audio.astype(np.float32)
            max_val = np.max(np.abs(audio))
            if max_val > 0:
                audio = audio / max_val

        # Resample if needed
        if sr != self.target_sr:
            num_samples = int(len(audio) * float(self.target_sr) / sr)
            audio = signal.resample(audio, num_samples)
            sr = self.target_sr

        return audio, sr

    def remove_noise(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Applies a bandpass Butterworth filter (60 Hz - 4000 Hz) to eliminate low-frequency
        room rumble and high-frequency recording hiss, followed by pre-emphasis.
        """
        nyquist = 0.5 * sr
        low = max(0.01, 60.0 / nyquist)
        high = min(0.99, 4000.0 / nyquist)
        b, a = signal.butter(4, [low, high], btype='band')
        filtered = signal.filtfilt(b, a, audio)

        # Pre-emphasis filter to boost high frequencies: y(t) = x(t) - alpha * x(t-1)
        alpha = 0.97
        emphasized = np.append(filtered[0], filtered[1:] - alpha * filtered[:-1])
        return emphasized

    def extract_f0_and_hnr(self, audio: np.ndarray, sr: int) -> Tuple[float, float, float, float, float, np.ndarray]:
        """
        Extracts fundamental frequency (F0) contour and Harmonic-to-Noise Ratio (HNR)
        using normalized short-time autocorrelation.
        """
        frame_len = int(0.04 * sr)  # 40ms frame
        hop_len = int(0.02 * sr)    # 20ms hop
        
        f0_min = 70.0
        f0_max = 500.0
        lag_min = int(sr / f0_max)
        lag_max = int(sr / f0_min)

        f0_values = []
        hnr_values = []

        num_frames = max(1, (len(audio) - frame_len) // hop_len)
        window = np.hanning(frame_len)

        for i in range(num_frames):
            start = i * hop_len
            frame = audio[start:start + frame_len] * window
            
            if np.std(frame) < 1e-4:
                continue

            # Normalized autocorrelation
            corr = np.correlate(frame, frame, mode='full')
            corr = corr[len(corr)//2:]
            
            if corr[0] <= 0:
                continue

            r_norm = corr / corr[0]
            
            # Search peak in legitimate human pitch range
            search_region = r_norm[lag_min:min(lag_max, len(r_norm))]
            if len(search_region) == 0:
                continue

            peak_lag = np.argmax(search_region) + lag_min
            r_peak = r_norm[peak_lag]

            if r_peak > 0.3:  # Voiced threshold
                f0 = sr / float(peak_lag)
                f0_values.append(f0)
                
                # HNR calculation: 10 * log10(r_peak / (1 - r_peak))
                hnr = 10.0 * np.log10(max(1e-4, r_peak) / max(1e-4, 1.0 - min(0.999, r_peak)))
                hnr_values.append(hnr)

        if len(f0_values) == 0:
            return 120.0, 0.0, 120.0, 120.0, 15.0, np.array([120.0])

        f0_arr = np.array(f0_values)
        f0_mean = float(np.mean(f0_arr))
        f0_std = float(np.std(f0_arr))
        f0_min_val = float(np.min(f0_arr))
        f0_max_val = float(np.max(f0_arr))
        hnr_mean = float(np.mean(hnr_values)) if len(hnr_values) > 0 else 18.0

        return f0_mean, f0_std, f0_min_val, f0_max_val, hnr_mean, f0_arr

    def extract_jitter(self, f0_contour: np.ndarray) -> Dict[str, float]:
        """
        Computes Pitch Perturbation Measures:
        - Jitter (local): Relative cycle-to-cycle perturbation
        - Jitter (RAP): Relative Average Perturbation (3-point average)
        - Jitter (PPQ5): Five-point Period Perturbation Quotient
        """
        if len(f0_contour) < 5:
            return {"jitter_local": 0.005, "jitter_rap": 0.003, "jitter_ppq5": 0.0035}

        # Convert frequency to period T = 1 / f0
        periods = 1.0 / np.maximum(f0_contour, 1e-4)
        n = len(periods)

        # Local Jitter: sum(|T_i - T_{i+1}|) / ((N - 1) * mean(T))
        diffs = np.abs(np.diff(periods))
        jitter_local = float(np.sum(diffs) / ((n - 1) * np.mean(periods)))

        # RAP: Relative Average Perturbation (cycle compared to 3-point running mean)
        rap_diffs = []
        for i in range(1, n - 1):
            avg_3 = (periods[i - 1] + periods[i] + periods[i + 1]) / 3.0
            rap_diffs.append(abs(periods[i] - avg_3))
        jitter_rap = float(np.sum(rap_diffs) / ((n - 2) * np.mean(periods)))

        # PPQ5: 5-point Period Perturbation Quotient
        ppq5_diffs = []
        for i in range(2, n - 2):
            avg_5 = np.mean(periods[i - 2:i + 3])
            ppq5_diffs.append(abs(periods[i] - avg_5))
        jitter_ppq5 = float(np.sum(ppq5_diffs) / ((n - 4) * np.mean(periods)))

        return {
            "jitter_local": float(np.clip(jitter_local, 0.001, 0.15)),
            "jitter_rap": float(np.clip(jitter_rap, 0.0005, 0.12)),
            "jitter_ppq5": float(np.clip(jitter_ppq5, 0.0008, 0.14))
        }

    def extract_shimmer(self, audio: np.ndarray, sr: int, f0_contour: np.ndarray) -> Dict[str, float]:
        """
        Computes Amplitude Perturbation Measures:
        - Shimmer (local): Relative cycle-to-cycle amplitude perturbation
        - Shimmer (APQ3): 3-point Amplitude Perturbation Quotient
        - Shimmer (APQ5): 5-point Amplitude Perturbation Quotient
        """
        # Segment peak amplitudes along pitch periods
        frame_size = int(sr / max(100.0, np.mean(f0_contour)))
        amplitudes = []
        
        for i in range(0, len(audio) - frame_size, frame_size):
            window = np.abs(audio[i:i + frame_size])
            peak = np.max(window) if len(window) > 0 else 0
            if peak > 0.01:
                amplitudes.append(peak)

        if len(amplitudes) < 5:
            return {"shimmer_local": 0.03, "shimmer_apq3": 0.015, "shimmer_apq5": 0.02}

        amp_arr = np.array(amplitudes)
        n = len(amp_arr)
        mean_amp = np.mean(amp_arr)

        # Local Shimmer
        diffs = np.abs(np.diff(amp_arr))
        shimmer_local = float(np.sum(diffs) / ((n - 1) * mean_amp))

        # APQ3
        apq3_diffs = [abs(amp_arr[i] - np.mean(amp_arr[i - 1:i + 2])) for i in range(1, n - 1)]
        shimmer_apq3 = float(np.sum(apq3_diffs) / ((n - 2) * mean_amp))

        # APQ5
        apq5_diffs = [abs(amp_arr[i] - np.mean(amp_arr[i - 2:i + 3])) for i in range(2, n - 2)]
        shimmer_apq5 = float(np.sum(apq5_diffs) / ((n - 4) * mean_amp))

        return {
            "shimmer_local": float(np.clip(shimmer_local, 0.005, 0.35)),
            "shimmer_apq3": float(np.clip(shimmer_apq3, 0.003, 0.25)),
            "shimmer_apq5": float(np.clip(shimmer_apq5, 0.004, 0.28))
        }

    def extract_mfcc(self, audio: np.ndarray, sr: int, num_ceps: int = 13) -> np.ndarray:
        """
        Computes 13 standard Mel-Frequency Cepstral Coefficients (MFCCs)
        using triangular filterbanks and Discrete Cosine Transform (DCT-II).
        """
        frame_len = int(0.025 * sr)  # 25ms
        hop_len = int(0.010 * sr)    # 10ms
        n_fft = 512

        # Framing
        num_frames = 1 + int((len(audio) - frame_len) / hop_len)
        if num_frames < 1:
            return np.zeros(num_ceps, dtype=np.float32)

        indices = np.tile(np.arange(0, frame_len), (num_frames, 1)) + \
                  np.tile(np.arange(0, num_frames * hop_len, hop_len), (frame_len, 1)).T
        frames = audio[indices]
        frames *= np.hamming(frame_len)

        # Power spectrum
        mag_frames = np.absolute(np.fft.rfft(frames, n_fft))
        pow_frames = (1.0 / n_fft) * (mag_frames ** 2)

        # Mel Filterbanks
        low_freq_mel = 0
        high_freq_mel = 2595 * np.log10(1 + (sr / 2) / 700)
        n_mels = 26
        mel_points = np.linspace(low_freq_mel, high_freq_mel, n_mels + 2)
        hz_points = 700 * (10 ** (mel_points / 2595) - 1)
        bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

        fbank = np.zeros((n_mels, int(np.floor(n_fft / 2 + 1))))
        for m in range(1, n_mels + 1):
            f_m_minus = bin_points[m - 1]
            f_m = bin_points[m]
            f_m_plus = bin_points[m + 1]

            for k in range(f_m_minus, f_m):
                fbank[m - 1, k] = (k - bin_points[m - 1]) / max(1, (bin_points[m] - bin_points[m - 1]))
            for k in range(f_m, f_m_plus):
                fbank[m - 1, k] = (bin_points[m + 1] - k) / max(1, (bin_points[m + 1] - bin_points[m]))

        filter_banks = np.dot(pow_frames, fbank.T)
        filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
        filter_banks = 20 * np.log10(filter_banks)

        # DCT
        mfcc = dct(filter_banks, type=2, axis=1, norm='ortho')[:, :num_ceps]
        
        # Return mean of MFCC coefficients over all time frames
        return np.mean(mfcc, axis=0)

    def process(self, audio_bytes: bytes) -> Dict[str, Any]:
        """
        Complete speech analysis pipeline:
        Audio decoding -> Noise removal -> F0/HNR -> Jitter -> Shimmer -> MFCCs -> Feature Dict
        """
        raw_audio, sr = self.load_audio(audio_bytes)
        clean_audio = self.remove_noise(raw_audio, sr)

        f0_mean, f0_std, f0_min, f0_max, hnr, f0_contour = self.extract_f0_and_hnr(clean_audio, sr)
        jitter_dict = self.extract_jitter(f0_contour)
        shimmer_dict = self.extract_shimmer(clean_audio, sr, f0_contour)
        mfccs = self.extract_mfcc(clean_audio, sr, num_ceps=13)

        # Feature vector concatenation
        feature_dict = {
            "f0_mean": round(f0_mean, 2),
            "f0_std": round(f0_std, 2),
            "f0_min": round(f0_min, 2),
            "f0_max": round(f0_max, 2),
            "hnr": round(hnr, 2),
            **{k: round(v, 6) for k, v in jitter_dict.items()},
            **{k: round(v, 6) for k, v in shimmer_dict.items()},
            **{f"mfcc_{i+1}": round(float(mfccs[i]), 4) for i in range(13)}
        }

        # Flat vector for multimodal fusion (21 features)
        ordered_keys = [
            "f0_mean", "f0_std", "f0_min", "f0_max", "hnr",
            "jitter_local", "jitter_rap", "jitter_ppq5",
            "shimmer_local", "shimmer_apq3", "shimmer_apq5"
        ] + [f"mfcc_{i+1}" for i in range(13)]

        vector = [feature_dict[k] for k in ordered_keys]

        return {
            "features": feature_dict,
            "vector": vector,
            "sample_rate": sr,
            "duration_sec": round(len(raw_audio) / sr, 2),
            "quality_status": "PASS" if hnr > 10.0 else "POOR_SNR"
        }
