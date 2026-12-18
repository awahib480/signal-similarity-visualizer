
"""
similarity_metrics.py

This module calculates similarity between two or more discrete-time signals.

It includes:
1. MSE, RMSE and MAE
2. Pearson correlation
3. Cosine similarity
4. Signal-to-noise ratio (SNR)
5. Cross-correlation
6. Normalized cross-correlation
7. Lag estimation
8. Signal alignment
9. Optional signal normalization
10. Before/after alignment comparison
11. Multi-signal comparison

Convention used for lag:
The estimated lag is the shift, in samples, that should be applied
to the CANDIDATE signal to align it with the REFERENCE signal.

Negative lag = advance candidate.
Positive lag = delay candidate.
"""

import numpy as np
import pandas as pd
from scipy import signal


# ---------------------------------------------------------
# COMMON VALIDATION
# ---------------------------------------------------------

def _validate_signal(x, name="Signal"):
    """Convert input into a valid one-dimensional float array."""

    x = np.asarray(x, dtype=float)

    if x.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if x.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    return x


def _validate_pair(reference, candidate):
    """Validate two signals used in sample-by-sample comparisons."""

    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    if len(reference) != len(candidate):
        raise ValueError(
            "Reference and candidate must have equal lengths. "
            "Estimate lag first and align the signals if necessary."
        )

    return reference, candidate


# ---------------------------------------------------------
# SIGNAL NORMALIZATION
# ---------------------------------------------------------

def normalize_signal(x, method="zscore"):
    """
    Normalize a signal.

    Methods:
        zscore: Zero mean and unit standard deviation.
        minmax: Scale values into [0, 1].
        peak: Divide by maximum absolute amplitude.
    """

    x = _validate_signal(x)

    method = method.lower()

    if method == "zscore":

        mean_value = np.mean(x)
        std_value = np.std(x)

        if std_value == 0:
            raise ValueError(
                "Cannot apply z-score normalization to a constant signal."
            )

        return (x - mean_value) / std_value

    elif method == "minmax":

        minimum = np.min(x)
        maximum = np.max(x)

        if maximum == minimum:
            return np.zeros_like(x)

        return (x - minimum) / (maximum - minimum)

    elif method == "peak":

        peak_value = np.max(np.abs(x))

        if peak_value == 0:
            return np.zeros_like(x)

        return x / peak_value

    else:
        raise ValueError(
            "Normalization method must be zscore, minmax, or peak."
        )


# ---------------------------------------------------------
# ERROR-BASED METRICS
# ---------------------------------------------------------

def calculate_mse(reference, candidate):
    """Calculate Mean Squared Error."""

    reference, candidate = _validate_pair(reference, candidate)

    error = reference - candidate

    return float(np.mean(error ** 2))


def calculate_rmse(reference, candidate):
    """Calculate Root Mean Squared Error."""

    return float(np.sqrt(calculate_mse(reference, candidate)))


def calculate_mae(reference, candidate):
    """Calculate Mean Absolute Error."""

    reference, candidate = _validate_pair(reference, candidate)

    return float(np.mean(np.abs(reference - candidate)))


# ---------------------------------------------------------
# CORRELATION-BASED METRICS
# ---------------------------------------------------------

def calculate_pearson(reference, candidate):
    """Calculate Pearson correlation coefficient."""

    reference, candidate = _validate_pair(reference, candidate)

    if np.std(reference) == 0 or np.std(candidate) == 0:
        return float("nan")

    return float(np.corrcoef(reference, candidate)[0, 1])


def calculate_cosine_similarity(reference, candidate):
    """Calculate cosine similarity."""

    reference, candidate = _validate_pair(reference, candidate)

    numerator = np.dot(reference, candidate)

    denominator = (
        np.linalg.norm(reference) * np.linalg.norm(candidate)
    )

    if denominator == 0:
        return float("nan")

    return float(numerator / denominator)


# ---------------------------------------------------------
# SIGNAL-TO-NOISE RATIO
# ---------------------------------------------------------

def calculate_snr(reference, candidate):
    """Calculate Signal-to-Noise Ratio in decibels."""

    reference, candidate = _validate_pair(reference, candidate)

    signal_power = np.sum(reference ** 2)
    error_power = np.sum((reference - candidate) ** 2)

    if signal_power == 0:

        if error_power == 0:
            return float("nan")

        return float("-inf")

    if error_power == 0:
        return float("inf")

    return float(10 * np.log10(signal_power / error_power))


# ---------------------------------------------------------
# CROSS-CORRELATION
# ---------------------------------------------------------

def calculate_cross_correlation(reference, candidate):
    """Calculate full cross-correlation and corresponding lags."""

    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    correlation = signal.correlate(
        reference,
        candidate,
        mode="full",
        method="auto"
    )

    lags = signal.correlation_lags(
        len(reference),
        len(candidate),
        mode="full"
    )

    return correlation, lags


# ---------------------------------------------------------
# NORMALIZED CROSS-CORRELATION
# ---------------------------------------------------------

def calculate_normalized_cross_correlation(reference, candidate):
    """Calculate overlap-normalized cross-correlation."""

    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    correlation, lags = calculate_cross_correlation(
        reference,
        candidate
    )

    normalized = np.full(len(lags), np.nan, dtype=float)

    n = len(reference)
    m = len(candidate)

    for index, lag in enumerate(lags):

        ref_start = max(0, lag)
        ref_end = min(n, m + lag)

        if ref_start >= ref_end:
            continue

        cand_start = ref_start - lag
        cand_end = ref_end - lag

        ref_overlap = reference[ref_start:ref_end]
        cand_overlap = candidate[cand_start:cand_end]

        ref_energy = np.sum(ref_overlap ** 2)
        cand_energy = np.sum(cand_overlap ** 2)

        denominator = np.sqrt(ref_energy * cand_energy)

        if denominator > 0:
            normalized[index] = correlation[index] / denominator

    return normalized, lags


# ---------------------------------------------------------
# LAG ESTIMATION
# ---------------------------------------------------------

def estimate_lag(
    reference,
    candidate,
    sampling_rate=1.0,
    min_overlap=None,
    max_lag_samples=None
):
    """Estimate correction lag needed to align candidate with reference."""

    reference = _validate_signal(reference, "Reference signal")
    candidate = _validate_signal(candidate, "Candidate signal")

    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError(
            "Sampling rate must be positive and finite."
        )

    if min_overlap is None:
        min_overlap = max(
            2,
            int(np.ceil(0.5 * min(len(reference), len(candidate))))
        )

    if not isinstance(min_overlap, (int, np.integer)):
        raise ValueError("Minimum overlap must be an integer.")

    if not 2 <= min_overlap <= min(len(reference), len(candidate)):
        raise ValueError(
            "Minimum overlap must be at least 2 and no greater "
            "than the length of the shorter signal."
        )

    if max_lag_samples is not None:

        if (
            not isinstance(max_lag_samples, (int, np.integer))
            or isinstance(max_lag_samples, (bool, np.bool_))
        ):
            raise ValueError(
                "Maximum lag must be a non-negative integer."
            )

        if max_lag_samples < 0:
            raise ValueError(
                "Maximum lag cannot be negative."
            )

    normalized, lags = calculate_normalized_cross_correlation(
        reference,
        candidate
    )

    valid_indices = []

    for index, lag in enumerate(lags):

        ref_start = max(0, lag)
        ref_end = min(
            len(reference),
            len(candidate) + lag
        )

        overlap_length = ref_end - ref_start

        enough_overlap = overlap_length >= min_overlap

        within_maximum_lag = (
            max_lag_samples is None
            or abs(lag) <= max_lag_samples
        )

        if (
            enough_overlap
            and within_maximum_lag
            and np.isfinite(normalized[index])
        ):
            valid_indices.append(index)

    if not valid_indices:
        raise ValueError(
            "No valid lag values satisfy the overlap and "
            "maximum-lag requirements."
        )

    valid_indices = np.asarray(valid_indices)

    best_index = valid_indices[
        np.argmax(np.abs(normalized[valid_indices]))
    ]

    best_lag = int(lags[best_index])

    peak_value = float(normalized[best_index])

    return {
        "lag_samples": best_lag,
        "lag_seconds": best_lag / sampling_rate,
        "peak_correlation": peak_value
    }


# ---------------------------------------------------------
# SIGNAL ALIGNMENT
# ---------------------------------------------------------

def align_signals(reference, candidate, lag_samples):
    """Align two equal-length signals using a correction lag."""

    reference, candidate = _validate_pair(reference, candidate)

    if not isinstance(lag_samples, (int, np.integer)):
        raise ValueError("Lag must be an integer number of samples.")

    lag = int(lag_samples)

    if abs(lag) >= len(reference):
        raise ValueError(
            "Lag is too large: no useful overlapping samples remain."
        )

    if lag > 0:

        aligned_reference = reference[lag:]
        aligned_candidate = candidate[:-lag]

    elif lag < 0:

        advance = abs(lag)

        aligned_reference = reference[:-advance]
        aligned_candidate = candidate[advance:]

    else:

        aligned_reference = reference.copy()
        aligned_candidate = candidate.copy()

    return aligned_reference, aligned_candidate


# ---------------------------------------------------------
# COMPLETE SIMILARITY REPORT
# ---------------------------------------------------------

def compare_signals(reference, candidate, normalization=None):
    """Calculate all main similarity metrics for two signals."""

    reference, candidate = _validate_pair(reference, candidate)

    if normalization is not None:

        reference = normalize_signal(reference, normalization)
        candidate = normalize_signal(candidate, normalization)

    return {
        "MSE": calculate_mse(reference, candidate),

        "RMSE": calculate_rmse(reference, candidate),

        "MAE": calculate_mae(reference, candidate),

        "Pearson": calculate_pearson(reference, candidate),

        "Cosine Similarity": calculate_cosine_similarity(
            reference,
            candidate
        ),

        "SNR (dB)": calculate_snr(reference, candidate)
    }


# ---------------------------------------------------------
# BEFORE AND AFTER ALIGNMENT COMPARISON
# ---------------------------------------------------------

def compare_before_after_alignment(
    reference,
    candidate,
    sampling_rate=1.0,
    normalization=None
):
    """Compare signals before and after lag correction."""

    reference, candidate = _validate_pair(reference, candidate)

    before_metrics = compare_signals(
        reference,
        candidate,
        normalization=normalization
    )

    lag_info = estimate_lag(
        reference,
        candidate,
        sampling_rate=sampling_rate
    )

    aligned_reference, aligned_candidate = align_signals(
        reference,
        candidate,
        lag_info["lag_samples"]
    )

    after_metrics = compare_signals(
        aligned_reference,
        aligned_candidate,
        normalization=normalization
    )

    return {
        "lag": lag_info,

        "before_alignment": before_metrics,

        "after_alignment": after_metrics,

        "aligned_reference": aligned_reference,

        "aligned_candidate": aligned_candidate
    }


# ---------------------------------------------------------
# MULTI-SIGNAL COMPARISON
# ---------------------------------------------------------

def compare_multiple_signals(
    reference,
    candidates,
    sampling_rate=1000,
    normalization=None
):
    """
    Compare one reference signal against multiple candidate signals.

    Parameters:
        reference:
            Original reference signal.

        candidates:
            Dictionary containing candidate names and signal arrays.

        sampling_rate:
            Sampling frequency in Hz.

        normalization:
            None, zscore, minmax, or peak.

    Returns:
        pandas DataFrame containing similarity metrics
        for every candidate.
    """

    # Validate the reference signal.
    reference = _validate_signal(
        reference,
        "Reference signal"
    )

    # Validate sampling frequency.
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError(
            "Sampling rate must be positive and finite."
        )

    # Ensure candidates are provided as a dictionary.
    if not isinstance(candidates, dict) or not candidates:
        raise ValueError(
            "Candidates must be a non-empty dictionary."
        )

    # Validate normalization selection.
    if normalization is not None:

        if normalization not in ["zscore", "minmax", "peak"]:
            raise ValueError(
                "Normalization must be None, zscore, minmax, or peak."
            )

    # Store the comparison results.
    results = []

    # Compare each candidate against the reference.
    for name, candidate in candidates.items():

        # Validate candidate signal.
        candidate = _validate_signal(
            candidate,
            f"{name} candidate"
        )

        # Both signals must have equal lengths.
        if len(reference) != len(candidate):
            raise ValueError(
                f"{name} has a different signal length "
                "from the reference."
            )

        # Calculate similarity metrics using the existing function.
        metrics = compare_signals(
            reference,
            candidate,
            normalization=normalization
        )

        # Add candidate name to the result.
        row = {
            "Signal": name
        }

        row.update(metrics)

        results.append(row)

    # Return results in tabular format.
    results_df = pd.DataFrame(results)

    return results_df
