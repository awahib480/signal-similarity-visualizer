import numpy as np

# Sampling settings
sampling_rate = 1000
duration = 1.0
frequency = 10

# Generate a 10 Hz sine wave
time = np.arange(
    0,
    duration,
    1 / sampling_rate
)

second_signal = np.sin(
    2 * np.pi * frequency * time
)

# Save the samples as a CSV file
np.savetxt(
    "second_signal.csv",
    second_signal,
    delimiter=","
)

print("Second signal saved successfully!")
