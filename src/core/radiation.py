"""
Radiation pattern geometry helpers.

This module contains data-only transforms used by both the GUI and ML plots.
Keeping the geometry here makes the plotting code thinner and easier to test.
"""

import numpy as np


def normalize_pattern_radius(values_db, floor_db=-30.0):
    """
    Convert dB-like pattern values into positive plotting radii.

    The peak becomes ``abs(floor_db)`` and values below the floor are clipped
    near zero. This preserves pattern shape while avoiding negative radii in
    polar and spherical plots.
    """
    values = np.asarray(values_db, dtype=float)
    if values.size == 0:
        return values
    peak = np.nanmax(values)
    radius = np.clip(values - peak, floor_db, 0.0) - floor_db
    return np.maximum(radius, 0.001)


def spherical_surface_from_cuts(azimuth_deg, elevation_deg, gain_db,
                                floor_db=-30.0):
    """
    Build a 3D radiation surface from azimuth/elevation gain cuts.

    Parameters
    ----------
    azimuth_deg : 1D array, length N
    elevation_deg : 1D array, length M
    gain_db : 2D array shaped (N, M)

    Returns
    -------
    tuple of 2D arrays: x, y, z, radius, all shaped (N, M)
    """
    azimuth = np.asarray(azimuth_deg, dtype=float)
    elevation = np.asarray(elevation_deg, dtype=float)
    gain = np.asarray(gain_db, dtype=float)

    expected_shape = (len(azimuth), len(elevation))
    if gain.shape != expected_shape:
        raise ValueError(
            f"gain_db must have shape {expected_shape}, got {gain.shape}")

    radius = normalize_pattern_radius(gain, floor_db=floor_db)
    az_grid, el_grid = np.meshgrid(
        np.radians(azimuth), np.radians(elevation), indexing="ij")

    x = radius * np.cos(el_grid) * np.cos(az_grid)
    y = radius * np.cos(el_grid) * np.sin(az_grid)
    z = radius * np.sin(el_grid)
    return x, y, z, radius


def resample_gain_cuts(azimuth_deg, elevation_deg, gain_db,
                       n_azimuth=73, n_elevation=37):
    """
    Linearly resample sparse azimuth/elevation gain cuts for smooth surfaces.

    Measurement exports often contain only a handful of azimuth/elevation cuts.
    The resampled grid is used only for visualisation; original values remain
    untouched for metrics and model training.
    """
    azimuth = np.asarray(azimuth_deg, dtype=float)
    elevation = np.asarray(elevation_deg, dtype=float)
    gain = np.asarray(gain_db, dtype=float)

    expected_shape = (len(azimuth), len(elevation))
    if gain.shape != expected_shape:
        raise ValueError(
            f"gain_db must have shape {expected_shape}, got {gain.shape}")

    az_order = np.argsort(azimuth)
    el_order = np.argsort(elevation)
    azimuth = azimuth[az_order]
    elevation = elevation[el_order]
    gain = gain[np.ix_(az_order, el_order)]

    if azimuth[0] != 0.0 or azimuth[-1] < 360.0:
        azimuth = np.append(azimuth, 360.0)
        gain = np.vstack([gain, gain[0:1, :]])

    new_azimuth = np.linspace(azimuth.min(), azimuth.max(), int(n_azimuth))
    new_elevation = np.linspace(
        elevation.min(), elevation.max(), int(n_elevation))

    by_azimuth = np.empty((len(new_azimuth), gain.shape[1]))
    for col in range(gain.shape[1]):
        by_azimuth[:, col] = np.interp(new_azimuth, azimuth, gain[:, col])

    resampled = np.empty((len(new_azimuth), len(new_elevation)))
    for row in range(by_azimuth.shape[0]):
        resampled[row, :] = np.interp(
            new_elevation, elevation, by_azimuth[row, :])

    return new_azimuth, new_elevation, resampled


def surface_from_1d_pattern(angle_deg, gain_db, n_phi=73, floor_db=-30.0):
    """
    Revolve a 1D gain cut into an approximate 3D radiation surface.

    This is useful for Gain files that contain only one angular cut. The result
    is marked as an approximation in the UI; full 3D files use measured
    azimuth/elevation cuts instead.
    """
    angle = np.asarray(angle_deg, dtype=float)
    gain = np.asarray(gain_db, dtype=float)
    if angle.shape != gain.shape:
        raise ValueError("angle_deg and gain_db must have the same shape")

    theta = np.radians(angle)
    phi = np.linspace(0.0, 2.0 * np.pi, int(n_phi))
    radius_line = normalize_pattern_radius(gain, floor_db=floor_db)
    radius = np.repeat(radius_line[:, np.newaxis], len(phi), axis=1)

    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    x = radius * np.sin(theta_grid) * np.cos(phi_grid)
    y = radius * np.sin(theta_grid) * np.sin(phi_grid)
    z = radius * np.cos(theta_grid)
    return x, y, z, radius
