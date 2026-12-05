"""Timed arc-length and yaw profiles for the paper and spin routes."""
import numpy as np


def paper_profile(path, sample_parameters, times, duration, initial_yaw):
    parameters = np.minimum(times / duration, 1.0)
    distances = np.interp(parameters, sample_parameters, path.arc_length)
    yaw = initial_yaw + 2 * np.pi * (distances / path.total_length)**2
    return distances, yaw


def spin_profile(path, spin_turns, times, duration, initial_yaw):
    fraction = np.minimum(times / duration, 1.0)
    distances = path.total_length * fraction**2 * (3 - 2 * fraction)
    # Interpolate cumulative yaw with zero angular speed at each reversal.
    phase = fraction * (len(spin_turns) - 1)
    segment = np.minimum(phase.astype(int), len(spin_turns) - 2)
    local_time = phase - segment
    blend = local_time**2 * (3 - 2 * local_time)
    turns = spin_turns[segment] + blend * np.diff(spin_turns)[segment]
    yaw = initial_yaw + 2 * np.pi * turns
    return distances, yaw
