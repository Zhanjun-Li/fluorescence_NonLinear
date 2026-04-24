"""
光谱预处理
"""
import numpy as np
from scipy import signal


class SpectrumPreprocessor:
    def __init__(self):
        pass

    def remove_nan(self, eem):
        """处理NaN值（用0填充）"""
        return np.nan_to_num(eem, nan=0.0, posinf=0.0, neginf=0.0)

    def flip_emission_wavelength(self, eem):
        """翻转发射波长顺序：640→300 翻为 300→640"""
        return np.fliplr(eem)

    def remove_rayleigh_scattering(self, eem, ex_wavelengths, em_wavelengths, width=15):
        """去除瑞利散射：Ex ≈ Em 和 Em ≈ 2*Ex 附近设为 0"""
        eem_clean = eem.copy()
        for i, ex in enumerate(ex_wavelengths):
            for j, em in enumerate(em_wavelengths):
                if abs(em - ex) < width or abs(em - 2 * ex) < width:
                    eem_clean[i, j] = 0
        return eem_clean

    def baseline_correction(self, eem, method='als'):
        """基线校正，method: 'als' 或 'subtract_min'"""
        if method == 'subtract_min':
            return eem - np.min(eem)
        elif method == 'als':
            eem_corrected = np.zeros_like(eem)
            for j in range(eem.shape[1]):
                eem_corrected[:, j] = self._als_baseline(eem[:, j])
            return eem_corrected
        return eem

    def _als_baseline(self, y, lam=1e5, p=0.01, niter=10):
        """Asymmetric Least Squares baseline correction"""
        L = len(y)
        D = np.diff(np.eye(L), 2)
        w = np.ones(L)
        for _ in range(niter):
            W = np.diag(w)
            Z = W + lam * D.T @ D
            z = np.linalg.solve(Z, w * y)
            w = p * (y > z) + (1 - p) * (y < z)
        return y - z

    def smooth_spectrum(self, eem, window_length=5, polyorder=2):
        """Savitzky-Golay 平滑（沿激发维度逐列平滑）"""
        eem_smooth = np.zeros_like(eem)
        for j in range(eem.shape[1]):
            if window_length < len(eem[:, j]):
                eem_smooth[:, j] = signal.savgol_filter(
                    eem[:, j], window_length=window_length, polyorder=polyorder
                )
            else:
                eem_smooth[:, j] = eem[:, j]
        return eem_smooth

    def normalize(self, eem, method='max'):
        """归一化，method: 'max' | 'l2' | 'standard'"""
        if method == 'max':
            max_val = np.max(eem)
            return eem / max_val if max_val > 0 else eem
        elif method == 'l2':
            norm = np.linalg.norm(eem)
            return eem / norm if norm > 0 else eem
        elif method == 'standard':
            return (eem - np.mean(eem)) / (np.std(eem) + 1e-8)
        return eem

    def preprocess_pipeline(self, eem, ex_wavelengths=None, em_wavelengths=None,
                            flip_em=True, remove_rayleigh=False,
                            baseline=True, smooth=True, normalize=True):
        """
        完整预处理流程：
        NaN处理 → 翻转发射维 → (可选)去瑞利散射 → 基线校正 → 平滑 → 归一化
        """
        eem = self.remove_nan(eem)

        if flip_em:
            eem = self.flip_emission_wavelength(eem)

        if remove_rayleigh and ex_wavelengths is not None and em_wavelengths is not None:
            eem = self.remove_rayleigh_scattering(eem, ex_wavelengths, em_wavelengths)

        if baseline:
            eem = self.baseline_correction(eem, method='subtract_min')

        if smooth:
            eem = self.smooth_spectrum(eem, window_length=5)

        if normalize:
            eem = self.normalize(eem, method='max')

        return eem