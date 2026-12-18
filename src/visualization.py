"""
visualization.py

This module contains visualization functions for the
Signal Similarity Visualizer project.

It provides:
1. Reference and second-signal waveform comparison
2. Overlaid signal plots
3. Difference/residual signal plots
4. Normalized cross-correlation versus lag
5. FFT magnitude spectrum

Each plotting function returns a Matplotlib figure.
This allows us to use the same functions in standalone tests
and later embed the figures inside our Tkinter desktop GUI.
"""

import numpy as np
import matplotlib.pyplot as plt

from src.similarity_metrics import (
    calculate_normalized_cross_correlation,
    estimate_lag
)


# ---------------------------------------------------------
# COMMON VALIDATION
# ---------------------------------------------------------

def _validate_signal(x, name="Signal"):
    """
    Convert the input into a one-dimensional floating-point array.

    This prevents plotting errors caused by empty arrays,
    invalid dimensions, or NaN/infinite values.
    """
    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if x.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains invalid values.")

    return x


def _validate_sampling_rate(sampling_rate):
    """Check that the sampling rate is a valid positive number."""
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive and finite.")


# ---------------------------------------------------------
# 1. ORIGINAL AND PROCESSED WAVEFORM COMPARISON
# ---------------------------------------------------------

def plot_waveform_comparison(
    reference,
    candidate,
    sampling_rate,
    reference_label="Reference Signal",
    candidate_label="Second Signal",
    candidate_sampling_rate=None
):
    """
    Plot the reference and second signals in separate subplots.

    Separate plots make it easier to inspect each signal's waveform.

    Both signals can have different lengths and sampling rates. Each gets
    its own time axis, starting at zero.
    """
    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    _validate_sampling_rate(sampling_rate)
    if candidate_sampling_rate is None:
        candidate_sampling_rate = sampling_rate
    _validate_sampling_rate(candidate_sampling_rate)

    # Each signal gets its own time axis.
    t_reference = np.arange(len(reference)) / sampling_rate
    t_candidate = np.arange(len(candidate)) / candidate_sampling_rate

    # Create two vertically arranged plots.
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    axes[0].plot(t_reference, reference, label=reference_label)
    axes[0].set_title(reference_label)
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].plot(t_candidate, candidate, label=candidate_label)
    axes[1].set_title(candidate_label)
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True)
    axes[1].legend()

    fig.suptitle("Waveform Comparison")
    fig.tight_layout()

    return fig


# ---------------------------------------------------------
# 2. OVERLAID SIGNAL COMPARISON
# ---------------------------------------------------------

def plot_overlaid_signals(
    reference,
    candidate,
    sampling_rate,
    reference_label="Reference Signal",
    candidate_label="Candidate Signal",
    candidate_sampling_rate=None
):
    """
    Plot two signals on the same axes.

    This makes differences in amplitude, shape, and timing
    easier to see.

    The signals may have different lengths.
    """
    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    _validate_sampling_rate(sampling_rate)
    if candidate_sampling_rate is None:
        candidate_sampling_rate = sampling_rate
    _validate_sampling_rate(candidate_sampling_rate)

    t_reference = np.arange(len(reference)) / sampling_rate
    t_candidate = np.arange(len(candidate)) / candidate_sampling_rate

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        t_reference,
        reference,
        label=reference_label
    )

    ax.plot(
        t_candidate,
        candidate,
        label=candidate_label,
        alpha=0.8
    )

    ax.set_title("Overlaid Signal Comparison")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig


# ---------------------------------------------------------
# 3. DIFFERENCE / RESIDUAL SIGNAL
# ---------------------------------------------------------

def plot_residual_signal(
    reference,
    candidate,
    sampling_rate,
    reference_label="Reference",
    candidate_label="Candidate"
):
    """
    Plot the difference between two signals.

    Residual = Reference - Candidate

    Both signals must have equal lengths because each sample
    is subtracted from its corresponding sample.

    This function does not automatically align signals.
    Align them first if a time shift is present.
    """
    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    _validate_sampling_rate(sampling_rate)

    if len(reference) != len(candidate):
        raise ValueError(
            "Residual calculation requires equal-length signals. "
            "Align the signals first."
        )

    # Calculate the sample-by-sample difference.
    residual = reference - candidate

    time = np.arange(len(residual)) / sampling_rate

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(time, residual, label="Residual")

    # A zero line helps identify where the signals match exactly.
    ax.axhline(
        y=0,
        linestyle="--",
        label="Zero Difference"
    )

    ax.set_title(
        f"Residual Signal: {reference_label} - {candidate_label}"
    )
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Difference Amplitude")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig


# ---------------------------------------------------------
# 4. NORMALIZED CROSS-CORRELATION VERSUS LAG
# ---------------------------------------------------------

def plot_correlation_vs_lag(
    reference,
    candidate,
    sampling_rate,
    show_estimated_lag=True
):
    """
    Plot normalized cross-correlation against time lag.

    The horizontal axis is displayed in seconds rather than
    sample numbers.

    The estimated correction lag is marked on the graph
    when show_estimated_lag is True.
    """
    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    _validate_sampling_rate(sampling_rate)

    # Calculate normalized correlation and corresponding sample lags.
    correlation, lags = calculate_normalized_cross_correlation(
        reference,
        candidate
    )

    # Convert lag in samples into lag in seconds.
    lag_seconds = lags / sampling_rate

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        lag_seconds,
        correlation,
        label="Normalized Cross-Correlation"
    )

    # Mark the lag that gives the strongest absolute valid correlation.
    if show_estimated_lag:

        # Use the same minimum-overlap rule as our lag estimator.
        lag_info = estimate_lag(
            reference,
            candidate,
            sampling_rate=sampling_rate
        )

        best_lag_seconds = lag_info["lag_seconds"]
        best_value = lag_info["peak_correlation"]

        ax.axvline(
            x=best_lag_seconds,
            linestyle="--",
            label=f"Estimated correction: {best_lag_seconds:.6f} s"
        )

        ax.scatter(
            best_lag_seconds,
            best_value,
            zorder=3
        )

    ax.set_title("Normalized Cross-Correlation vs Lag")
    ax.set_xlabel("Lag (seconds)")
    ax.set_ylabel("Normalized Correlation")
    ax.grid(True)
    ax.legend()

    fig.tight_layout()

    return fig


# ---------------------------------------------------------
# 5. FFT MAGNITUDE SPECTRUM
# ---------------------------------------------------------

def calculate_fft_spectrum(
    x,
    sampling_rate,
    window=None
):
    """
    Calculate the one-sided FFT magnitude spectrum of a real signal.

    Parameters:
        x:
            Input signal samples.

        sampling_rate:
            Sampling frequency in Hz.

        window:
            None or "hann".

            A Hann window reduces spectral leakage when the
            signal does not contain an integer number of cycles
            within the observed record.

    Returns:
        frequencies:
            Non-negative frequency values in Hz.

        magnitude:
            One-sided amplitude spectrum.

    Amplitude scaling:
        The FFT is divided by the sum of window coefficients.
        Interior positive-frequency bins are doubled to account
        for the omitted negative-frequency components.

        DC and, for even N, the Nyquist bin are not doubled.
    """
    x = _validate_signal(x)
    _validate_sampling_rate(sampling_rate)

    number_of_samples = len(x)

    # Select the window applied before the FFT.
    if window is None:
        window_values = np.ones(number_of_samples)

    elif window.lower() == "hann":
        window_values = np.hanning(number_of_samples)

    else:
        raise ValueError("Window must be None or 'hann'.")

    # Apply the selected window to the signal.
    windowed_signal = x * window_values

    # Calculate the real FFT, which contains non-negative frequencies.
    fft_values = np.fft.rfft(windowed_signal)

    # Normalize amplitude using the sum of the window coefficients.
    window_sum = np.sum(window_values)

    if window_sum == 0:
        raise ValueError(
            "Window has zero total amplitude. "
            "Use a longer signal."
        )

    magnitude = np.abs(fft_values) / window_sum

    # Convert FFT bins into their actual frequency values in Hz.
    frequencies = np.fft.rfftfreq(
        number_of_samples,
        d=1.0 / sampling_rate
    )

    # Convert the two-sided amplitude into a one-sided spectrum.
    # DC is not doubled.
    if number_of_samples % 2 == 0:

        # For even N, the final bin is the Nyquist frequency.
        # It must not be doubled either.
        if len(magnitude) > 2:
            magnitude[1:-1] *= 2

    else:
        # For odd N, there is no exact Nyquist bin.
        if len(magnitude) > 1:
            magnitude[1:] *= 2

    return frequencies, magnitude


def plot_fft_spectrum(
    x,
    sampling_rate,
    title="FFT Magnitude Spectrum",
    window=None
):
    """
    Calculate and plot the one-sided FFT magnitude spectrum.

    The horizontal axis represents frequency in Hz.
    The vertical axis represents signal amplitude.
    """
    frequencies, magnitude = calculate_fft_spectrum(
        x,
        sampling_rate,
        window=window
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(frequencies, magnitude)

    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.grid(True)

    # Frequencies above Nyquist cannot be represented correctly
    # by the sampled signal, so the plot ends at Nyquist.
    ax.set_xlim(0, sampling_rate / 2)

    fig.tight_layout()

    return fig
