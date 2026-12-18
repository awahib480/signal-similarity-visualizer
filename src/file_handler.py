import numpy as np
import pandas as pd
from pathlib import Path
from scipy.io import wavfile


def load_signal(file_path, sampling_rate=1000, column=0):
    """
    Load a signal from CSV, TXT, or WAV.

    Returns:
        t  : Time array
        x  : Signal samples
        fs : Sampling frequency
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    # --------------------------------
    # CSV FILE
    # --------------------------------
    if extension == ".csv":

        if sampling_rate <= 0:
            raise ValueError("Sampling rate must be positive.")

        data = pd.read_csv(
            file_path,
            header=None,
            comment="#"
        )

        data = data.apply(pd.to_numeric, errors="coerce")
        data = data.dropna(how="all")

        if data.empty:
            raise ValueError("CSV file contains no numeric data.")

        if not isinstance(column, int) or column < 0:
            raise ValueError("Column must be a non-negative integer.")

        if column >= data.shape[1]:
            raise ValueError("Selected CSV column does not exist.")

        x = data.iloc[:, column].dropna().to_numpy(dtype=float)
        fs = float(sampling_rate)

    # --------------------------------
    # TXT FILE
    # --------------------------------
    elif extension == ".txt":

        if sampling_rate <= 0:
            raise ValueError("Sampling rate must be positive.")

        try:
            x = np.loadtxt(file_path, dtype=float)
        except ValueError as error:
            raise ValueError(
                "TXT must contain numeric samples, one per line."
            ) from error

        x = np.asarray(x, dtype=float).flatten()
        fs = float(sampling_rate)

    # --------------------------------
    # WAV AUDIO FILE
    # --------------------------------
    elif extension == ".wav":

        fs, x = wavfile.read(file_path)

        # Convert integer audio into approximately [-1, 1]
        if np.issubdtype(x.dtype, np.integer):

            info = np.iinfo(x.dtype)

            if np.issubdtype(x.dtype, np.signedinteger):
                x = x.astype(float) / max(abs(info.min), info.max)
            else:
                midpoint = (info.max + 1) / 2
                x = (x.astype(float) - midpoint) / midpoint

        else:
            x = x.astype(float)

        # Convert stereo audio into mono
        if x.ndim == 2:
            x = np.mean(x, axis=1)

        elif x.ndim != 1:
            raise ValueError("Unsupported WAV audio dimensions.")

        fs = float(fs)

    else:
        raise ValueError(
            "Unsupported file format. Use CSV, TXT or WAV."
        )

    # --------------------------------
    # COMMON VALIDATION
    # --------------------------------
    if x.size == 0:
        raise ValueError("Signal is empty.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Signal contains NaN or infinite values.")

    if fs <= 0:
        raise ValueError("Invalid sampling frequency.")

    # Generate time axis
    t = np.arange(len(x)) / fs

    return t, x, fs


# --------------------------------
# TEST FILE
# --------------------------------
if __name__ == "__main__":

    import matplotlib.pyplot as plt

    file_path = input(
        "Enter CSV, TXT or WAV file path: "
    ).strip().strip('"')

    try:
        t, x, fs = load_signal(file_path)

        print("\nSignal loaded successfully!")
        print("Sampling frequency:", fs, "Hz")
        print("Number of samples:", len(x))
        print("Duration:", len(x) / fs, "seconds")
        print("Maximum amplitude:", np.max(x))
        print("Minimum amplitude:", np.min(x))

        plt.figure(figsize=(10, 4))
        plt.plot(t, x)

        plt.title("Imported Signal")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    except Exception as error:
        print("Error:", error)
