from pathlib import Path
import numpy as np
import pandas as pd

# Output folder
OUTPUT = Path(__file__).resolve().parent / "matlab"
OUTPUT.mkdir(exist_ok=True)

# Sampling parameters
Fs = 1000
duration = 1.0
N = int(Fs * duration)
t = np.arange(N) / Fs

# 1. Generate reference sine signal
x = np.sin(2 * np.pi * 5 * t)

# 2. Amplitude scaling
scaled = 2 * x

# 3. Shift signal right by 10 samples
shifted = np.zeros_like(x)
shifted[10:] = x[:-10]

# 4. Convolution test
a = np.array([1, 2, 3], dtype=float)
b = np.array([2, 1], dtype=float)
conv_result = np.convolve(a, b, mode="full")

# 5. Similarity metrics
error = x - scaled

mse = np.mean(error ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(error))

pearson = np.corrcoef(x, scaled)[0, 1]

cosine = (
    np.dot(x, scaled) /
    (np.linalg.norm(x) * np.linalg.norm(scaled))
)

snr = 10 * np.log10(
    np.mean(x ** 2) / np.mean(error ** 2)
)

# 6. Cross-correlation and correction lag
correlation = np.correlate(x, shifted, mode="full")
lags = np.arange(-(len(shifted) - 1), len(x))

correlation_lag = int(lags[np.argmax(correlation)])

# This is the shift to apply to the candidate.
correction_lag = correlation_lag

# 7. FFT magnitude
X = np.fft.rfft(x)
frequencies = np.fft.rfftfreq(N, d=1/Fs)

magnitude = np.abs(X) / N
magnitude[1:-1] *= 2

peak_index = np.argmax(magnitude)

fft_frequency = frequencies[peak_index]
fft_magnitude = magnitude[peak_index]

# 8. Export signals
pd.DataFrame({
    "time": t,
    "reference": x,
    "scaled": scaled,
    "shifted": shifted
}).to_csv(
    OUTPUT / "verification_signals.csv",
    index=False
)

# 9. Export expected metrics
pd.DataFrame({
    "metric": [
        "MSE",
        "RMSE",
        "MAE",
        "Pearson",
        "Cosine",
        "SNR",
        "FFT_Frequency",
        "FFT_Magnitude",
        "Correlation_Lag",
        "Correction_Lag"
    ],
    "python_value": [
        mse,
        rmse,
        mae,
        pearson,
        cosine,
        snr,
        fft_frequency,
        fft_magnitude,
        correlation_lag,
        correction_lag
    ]
}).to_csv(
    OUTPUT / "python_expected_metrics.csv",
    index=False
)

# 10. Export convolution
pd.DataFrame({
    "sample": np.arange(len(conv_result)),
    "python_convolution": conv_result
}).to_csv(
    OUTPUT / "python_convolution.csv",
    index=False
)

print("\nPYTHON VERIFICATION FILES CREATED")
print("---------------------------------")
print("Reference samples:", N)
print("Sampling rate:", Fs, "Hz")
print("FFT peak frequency:", fft_frequency, "Hz")
print("FFT peak magnitude:", fft_magnitude)
print("Convolution:", conv_result)
print("Correction lag:", correction_lag, "samples")
print("\nFiles saved in:", OUTPUT)
