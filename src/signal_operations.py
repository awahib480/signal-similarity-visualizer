"""
signal_operations.py

This module contains the main digital signal processing operations
used by the Signal Similarity Visualizer.

Important:
- All operations return new arrays.
- The original input signal is never modified.
- Signals are represented as one-dimensional NumPy arrays.
"""

import numpy as np
from scipy import signal


def _validate_signal(x, name="Signal"):
    """
    Check that the input is a valid, non-empty, one-dimensional signal.

    This helper function is used by other operations to avoid repeating
    the same validation code.
    """
    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")

    if x.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    return x


def shift_signal(x, shift_samples):
    """
    Shift a signal by a specified number of samples.

    Positive shift:
        Delays the signal (moves it to the right).

    Negative shift:
        Advances the signal (moves it to the left).

    Vacated sample positions are filled with zeros.
    The output has the same length as the input.
    """
    x = _validate_signal(x)

    if not isinstance(shift_samples, (int, np.integer)):
        raise ValueError("Shift must be an integer number of samples.")

    # np.roll moves samples circularly, so we use zeros afterward
    # to prevent samples from wrapping around the array.
    y = np.zeros_like(x)

    if shift_samples == 0:
        y[:] = x

    elif shift_samples > 0:
        if shift_samples < len(x):
            y[shift_samples:] = x[:-shift_samples]

    else:
        advance = abs(shift_samples)

        if advance < len(x):
            y[:-advance] = x[advance:]

    return y


def reverse_signal(x):
    """
    Reverse the order of samples in a finite signal.

    Example:
        [1, 2, 3, 4] becomes [4, 3, 2, 1].

    The original signal remains unchanged.
    """
    x = _validate_signal(x)

    return x[::-1].copy()


def scale_signal(x, factor):
    """
    Multiply every sample by an amplitude scaling factor.

    Example:
        If x = [1, 2, 3] and factor = 2,
        the result is [2, 4, 6].
    """
    x = _validate_signal(x)

    if not np.isfinite(factor):
        raise ValueError("Scaling factor must be finite.")

    return x * factor


def _validate_compatible_signals(x, y):
    """
    Validate two signals before performing sample-by-sample operations.

    Both signals must have the same number of samples.
    Their sampling rates must also match; sampling rates are checked
    by the caller because this helper receives arrays only.
    """
    x = _validate_signal(x, "First signal")
    y = _validate_signal(y, "Second signal")

    if len(x) != len(y):
        raise ValueError(
            "Both signals must have the same number of samples."
        )

    return x, y


def add_signals(x, y):
    """Add two compatible signals sample by sample."""
    x, y = _validate_compatible_signals(x, y)
    return x + y


def subtract_signals(x, y):
    """Subtract the second signal from the first, sample by sample."""
    x, y = _validate_compatible_signals(x, y)
    return x - y


def multiply_signals(x, y):
    """Multiply two compatible signals sample by sample."""
    x, y = _validate_compatible_signals(x, y)
    return x * y


def _validate_scalar_value(value, name="Value"):
    """Convert an arithmetic operand to a finite floating-point scalar."""
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid number.") from error

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return value


def add_constant(x, value):
    """Add a numeric constant to every sample of a signal."""
    x = _validate_signal(x)
    value = _validate_scalar_value(value, "Addition value")
    return x + value


def subtract_constant(x, value):
    """Subtract a numeric constant from every sample of a signal."""
    x = _validate_signal(x)
    value = _validate_scalar_value(value, "Subtraction value")
    return x - value


def multiply_by_constant(x, value):
    """Multiply every sample of a signal by a numeric constant."""
    x = _validate_signal(x)
    value = _validate_scalar_value(value, "Multiplication value")
    return x * value


def convolve_signals(x, h):
    """
    Perform linear convolution of two finite signals.

    The output length is N + M - 1, where:
        N = length of the first signal
        M = length of the second signal

    This is full linear convolution, not circular convolution.
    """
    x = _validate_signal(x, "First signal")
    h = _validate_signal(h, "Second signal")

    return np.convolve(x, h, mode="full")


def add_noise(x, noise_std, random_state=None):
    """
    Add zero-mean Gaussian noise to a signal.

    noise_std:
        Standard deviation of the added noise.

    random_state:
        Optional integer seed. Supplying the same seed makes the
        generated noise repeatable, which is useful for testing.
    """
    x = _validate_signal(x)

    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Noise standard deviation must be non-negative.")

    # Create a random number generator. A fixed seed produces
    # the same noise sequence each time the function is called.
    rng = np.random.default_rng(random_state)

    # Generate Gaussian noise with mean zero and the requested standard
    # deviation, then add it to a new signal array.
    noise = rng.normal(
        loc=0.0,
        scale=noise_std,
        size=len(x)
    )

    return x + noise


def apply_filter(
    x,
    sampling_rate,
    filter_type="lowpass",
    cutoff=100,
    method="IIR",
    order=4
):
    """
    Apply a low-pass, high-pass, or band-pass digital filter.

    filter_type:
        "lowpass", "highpass", or "bandpass"

    cutoff:
        For low-pass and high-pass: one frequency in Hz.
        For band-pass: (lower_frequency, upper_frequency) in Hz.

    method:
        "FIR" or "IIR"

    order:
        FIR: controls the approximate filter length.
        IIR: controls the Butterworth filter order.

    Forward-backward filtering is used to avoid a net phase shift.
    It may produce edge effects near the beginning and end of a signal.
    """

    x = _validate_signal(x)

    # Check sampling frequency and filter order.
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive and finite.")

    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Filter order must be a positive integer.")

    nyquist = sampling_rate / 2

    filter_type = filter_type.lower()
    method = method.upper()

    # Convert cutoff frequencies into the format expected by SciPy.
    if filter_type in ["lowpass", "highpass"]:

        if not np.isscalar(cutoff):
            raise ValueError(
                "Low-pass and high-pass filters need one cutoff frequency."
            )

        if not np.isfinite(cutoff) or not 0 < cutoff < nyquist:
            raise ValueError(
                f"Cutoff must be between 0 and Nyquist ({nyquist} Hz)."
            )

        normalized_cutoff = float(cutoff)

    elif filter_type == "bandpass":

        if len(cutoff) != 2:
            raise ValueError(
                "Band-pass cutoff must contain two frequencies."
            )

        low, high = cutoff

        if not (0 < low < high < nyquist):
            raise ValueError(
                "Band-pass frequencies must satisfy "
                "0 < low < high < Nyquist."
            )

        normalized_cutoff = [low, high]

    else:
        raise ValueError(
            "Filter type must be lowpass, highpass, or bandpass."
        )

    # Design the selected filter.
    if method == "FIR":

        # FIR filters have a finite impulse response.
        # Use an odd number of taps for convenient symmetric designs.
        number_of_taps = order + 1

        if number_of_taps % 2 == 0:
            number_of_taps += 1

        if filter_type == "lowpass":
            pass_type = "lowpass"
        elif filter_type == "highpass":
            pass_type = "highpass"
        else:
            pass_type = "bandpass"

        coefficients = signal.firwin(
            numtaps=number_of_taps,
            cutoff=normalized_cutoff,
            pass_zero=pass_type,
            fs=sampling_rate
        )

        # Apply the FIR filter in both directions to remove net phase shift.
        try:
            filtered = signal.filtfilt(coefficients, [1.0], x)
        except ValueError as error:
            raise ValueError(
                "Signal is too short for this FIR filter. "
                "Use a longer signal or a lower filter order."
            ) from error

    elif method == "IIR":

        # Butterworth IIR filters have a smooth passband response.
        # Second-order sections improve numerical stability.
        sos = signal.butter(
            N=order,
            Wn=normalized_cutoff,
            btype=filter_type,
            fs=sampling_rate,
            output="sos"
        )

        # Forward-backward filtering avoids net phase shift.
        try:
            filtered = signal.sosfiltfilt(sos, x)
        except ValueError as error:
            raise ValueError(
                "Signal is too short for this IIR filter. "
                "Use a longer signal or a lower filter order."
            ) from error

    else:
        raise ValueError("Filter method must be FIR or IIR.")

    return filtered
