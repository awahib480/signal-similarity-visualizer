
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat


def _validate_signal(time, signal):
    """Check that time and signal are valid, matching 1-D arrays."""
    time = np.asarray(time, dtype=float).ravel()
    signal = np.asarray(signal, dtype=float).ravel()

    if len(time) == 0 or len(signal) == 0:
        raise ValueError("Time and signal cannot be empty.")

    if len(time) != len(signal):
        raise ValueError("Time and signal must have the same number of samples.")

    if not np.all(np.isfinite(time)) or not np.all(np.isfinite(signal)):
        raise ValueError("Time and signal must contain only finite values.")

    return time, signal


def save_signal_csv(file_path, time, signal, signal_name="signal"):
    """Save a signal and its time axis to a CSV file."""
    time, signal = _validate_signal(time, signal)

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame({
        "time": time,
        signal_name: signal
    })

    dataframe.to_csv(path, index=False)
    return str(path)


def save_signal_mat(file_path, time, signal, signal_name="signal",
                    sampling_rate=None):
    """Save a signal to a MATLAB-compatible MAT file."""
    time, signal = _validate_signal(time, signal)

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "time": time,
        signal_name: signal
    }

    if sampling_rate is not None:
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("Sampling rate must be a positive finite number.")
        data["sampling_rate"] = float(sampling_rate)

    savemat(path, data)
    return str(path)


def save_plot_image(file_path, figure, dpi=300):
    """Save a Matplotlib figure as an image."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if figure is None:
        raise ValueError("A valid Matplotlib figure is required.")

    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    return str(path)


def save_comparison_csv(file_path, dataframe):
    """Save a multi-signal comparison results table as CSV."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(path, index=False)
    return str(path)
