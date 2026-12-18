
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal


def generate_signal(
    signal_type,
    amplitude=1.0,
    frequency=5.0,
    sampling_rate=1000,
    duration=1.0,
    phase=0.0,
    impulse_index=0,
    step_index=0
):
    """
    Generate different types of discrete-time signals.

    Returns:
        t : Time array
        x : Generated signal samples
    """

    # Validate parameters
    if sampling_rate <= 0:
        raise ValueError("Sampling rate must be positive.")

    if duration <= 0:
        raise ValueError("Duration must be positive.")

    if not np.isfinite(amplitude):
        raise ValueError("Amplitude must be finite.")

    if not np.isfinite(frequency) or frequency <= 0:
        if signal_type.lower() in [
            "sine", "square", "triangular", "sawtooth"
        ]:
            raise ValueError("Frequency must be positive.")

    if not np.isfinite(phase):
        raise ValueError("Phase must be finite.")

    # Calculate number of samples
    N = int(round(sampling_rate * duration))

    if N < 1:
        raise ValueError("Signal must contain at least one sample.")

    # Generate sample indices and time array
    n = np.arange(N)
    t = n / sampling_rate

    # Generate selected signal
    signal_type = signal_type.lower()

    if signal_type == "sine":

        x = amplitude * np.sin(
            2 * np.pi * frequency * t + phase
        )

    elif signal_type == "square":

        x = amplitude * signal.square(
            2 * np.pi * frequency * t + phase
        )

    elif signal_type == "triangular":

        x = amplitude * signal.sawtooth(
            2 * np.pi * frequency * t + phase,
            width=0.5
        )

    elif signal_type == "sawtooth":

        x = amplitude * signal.sawtooth(
            2 * np.pi * frequency * t + phase
        )

    elif signal_type == "impulse":

        if not 0 <= impulse_index < N:
            raise ValueError("Invalid impulse index.")

        x = np.zeros(N)
        x[impulse_index] = amplitude

    elif signal_type == "step":

        if not 0 <= step_index < N:
            raise ValueError("Invalid step index.")

        x = np.zeros(N)
        x[step_index:] = amplitude

    else:
        raise ValueError(
            "Unsupported signal type. "
            "Choose sine, square, triangular, sawtooth, "
            "impulse or step."
        )

    return t, x


def plot_signal(t, x, signal_type):

    plt.figure(figsize=(10, 4))

    if signal_type.lower() in ["impulse", "step"]:
        plt.stem(t, x)
    else:
        plt.plot(t, x)

    plt.title(f"{signal_type.capitalize()} Signal")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Run this file directly to test signal generation
if __name__ == "__main__":

    t, x = generate_signal(
        signal_type="sine",
        amplitude=1,
        frequency=5,
        sampling_rate=1000,
        duration=1,
        phase=0
    )

    plot_signal(t, x, "sine")
