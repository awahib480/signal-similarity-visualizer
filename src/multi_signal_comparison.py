
"""
Multi-signal comparison module.

Purpose:
    Compare one reference signal with multiple candidate signals.
    Calculate similarity metrics for each candidate and collect
    the results in a Pandas DataFrame.

Important:
    This first version requires all signals to have:
    - The same sampling rate.
    - The same number of samples.

    We enforce these conditions so that metrics such as MSE,
    RMSE, MAE, Pearson correlation, and cosine similarity
    compare corresponding samples correctly.
"""

import numpy as np
import pandas as pd

from src.similarity_metrics import (
    compare_signals,
    estimate_lag
)


def compare_multiple_signals(
    reference,
    candidates,
    sampling_rate,
    normalization=None,
    candidate_sampling_rates=None,
    max_lag_samples=50
):
    """
    Compare one reference signal against multiple candidates.

    Parameters
    ----------
    reference : array-like
        The original reference signal.

    candidates : dict
        Dictionary containing candidate names and signal arrays.
        Example:
            {
                "Identical": signal_1,
                "Noisy": signal_2
            }

    sampling_rate : float
        Sampling rate of the reference signal in Hz.

    normalization : str or None
        Optional normalization method:
        None, "zscore", "minmax", or "peak".

    candidate_sampling_rates : dict or None
        Optional dictionary containing the sampling rate
        of each candidate signal.

    Returns
    -------
    pandas.DataFrame
        A table containing the similarity metrics for every candidate.
    """

    # Convert the reference signal into a NumPy array.
    reference = np.asarray(reference, dtype=float)

    # Check that the reference is a valid one-dimensional signal.
    if reference.ndim != 1 or len(reference) < 2:
        raise ValueError(
            "Reference signal must be one-dimensional "
            "and contain at least two samples."
        )

    # Check that the reference contains only finite values.
    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference signal contains invalid values.")

    # Validate the sampling rate.
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("Sampling rate must be a positive number.")

    # Ensure that at least one candidate has been provided.
    if not isinstance(candidates, dict) or len(candidates) == 0:
        raise ValueError(
            "Candidates must be a non-empty dictionary."
        )

    # Store each candidate's results in this list.
    results = []

    # Process each candidate one at a time.
    for candidate_name, candidate_signal in candidates.items():

        # Convert the candidate into a NumPy array.
        candidate_signal = np.asarray(
            candidate_signal,
            dtype=float
        )

        # Check the candidate's dimensions.
        if candidate_signal.ndim != 1 or len(candidate_signal) < 2:
            raise ValueError(
                f"Candidate '{candidate_name}' must be "
                "one-dimensional and contain at least two samples."
            )

        # Reject NaN and infinite values.
        if not np.all(np.isfinite(candidate_signal)):
            raise ValueError(
                f"Candidate '{candidate_name}' contains invalid values."
            )

        # Similarity metrics require corresponding samples.
        if len(candidate_signal) != len(reference):
            raise ValueError(
                f"Candidate '{candidate_name}' has "
                f"{len(candidate_signal)} samples, but the reference "
                f"has {len(reference)} samples. "
                "Both signals must have equal lengths."
            )

        # If candidate sampling rates were supplied,
        # verify that this candidate uses the reference rate.
        if candidate_sampling_rates is not None:

            if candidate_name not in candidate_sampling_rates:
                raise ValueError(
                    f"Sampling rate missing for '{candidate_name}'."
                )

            candidate_fs = candidate_sampling_rates[candidate_name]

            if not np.isfinite(candidate_fs) or candidate_fs <= 0:
                raise ValueError(
                    f"Invalid sampling rate for '{candidate_name}'."
                )

            if not np.isclose(candidate_fs, sampling_rate):
                raise ValueError(
                    f"Sampling rate mismatch for '{candidate_name}'. "
                    f"Reference: {sampling_rate} Hz, "
                    f"candidate: {candidate_fs} Hz."
                )

        # Calculate the similarity metrics.
        metrics = compare_signals(
            reference,
            candidate_signal,
            normalization=normalization
        )

        # Estimate the correction lag needed to align the candidate
        # with the reference.
        lag_information = estimate_lag(
            reference,
            candidate_signal,
            sampling_rate=sampling_rate,
            max_lag_samples=max_lag_samples
        )

        # Combine the candidate name, metrics, and lag information.
        row = {
            "Candidate": candidate_name,
            **metrics,
            "Estimated Lag (samples)": lag_information["lag_samples"],
            "Estimated Lag (seconds)": lag_information["lag_seconds"],
            "Peak Correlation": lag_information["peak_correlation"]
        }

        # Add this candidate's results to the table data.
        results.append(row)

    # Convert the collected results into a Pandas DataFrame.
    results_table = pd.DataFrame(results)

    # Return the completed comparison table.
    return results_table
