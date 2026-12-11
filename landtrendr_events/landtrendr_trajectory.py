"""Trajectory construction stages from Kennedy, Yang & Cohen (2010), §§2.5.2–3."""

import numpy as np
from scipy.special import fdtrc

from .landtrendr_despike import dampen_spikes


def linear_fit(years, values, anchor=None):
    # Accumulate in observation order to preserve the reference's decisions on near-ties.
    time = years - years[0]
    time_squared = np.cumsum(time * time)[-1]
    if anchor is None:
        count = len(time)
        time_sum = np.cumsum(time)[-1]
        value_sum = np.cumsum(values)[-1]
        cross_sum = np.cumsum(time * values)[-1]
        slope = (count * cross_sum - time_sum * value_sum) / (count * time_squared - time_sum ** 2)
        return (value_sum - slope * time_sum) / count + slope * time
    slope = np.cumsum(time * (values - anchor))[-1] / time_squared
    return anchor + slope * time


def propose_vertices(years, values, max_segments, overshoot=3, *, idl_rules=False):
    """Split high-MSE intervals, then remove vertices with weak angle changes."""
    years, values = np.asarray(years, dtype=float), np.asarray(values, dtype=float)
    if (years.ndim != 1 or years.shape != values.shape or len(years) < 2
            or not np.isfinite(years).all() or not np.isfinite(values).all()
            or np.any(np.diff(years) <= 0)):
        raise ValueError("Expected at least two finite observations with increasing years")
    if max_segments < 1 or overshoot < 0:
        raise ValueError("Expected a positive maximum segment count and nonnegative overshoot")
    vertices = [0, len(years) - 1]
    target_count = max_segments + overshoot + 1
    if idl_rules:
        target_count = min(target_count, len(years) - 2)
    interval_scores = {}
    while len(vertices) < target_count:
        best_mse = 0.0
        split = None
        for segment, (left, right) in enumerate(zip(vertices, vertices[1:])):
            if right - left < 2:
                continue
            interval = (left, right)
            if interval not in interval_scores:
                window = slice(left, right + 1)
                observations = values[window]
                residual = observations - linear_fit(years[window], observations)
                mse = np.cumsum(residual * residual)[-1] / len(residual)
                candidates = np.abs(residual[1:-1])
                if idl_rules and right == len(years) - 1 and values[right] <= values[right - 1]:
                    candidates[-1] = 0
                offset = int(np.argmax(candidates))
                interval_scores[interval] = (mse if candidates[offset] > 0 else 0, left + 1 + offset)
            mse, position = interval_scores[interval]
            if mse > best_mse:
                best_mse = mse
                split = (segment + 1, position)
        if split is None:
            break
        vertices.insert(*split)

    value_range = np.ptp(values)
    scaled = ((values - np.min(values)) / value_range) * np.ptp(years) if value_range else values - values[0]
    if idl_rules and len(vertices) <= 3:
        return np.asarray(vertices)
    while len(vertices) - 1 > max_segments:
        changes = np.diff(scaled[vertices])
        angles = np.arctan(changes / np.diff(years[vertices]))
        if idl_rules:
            weights = 1 + np.maximum(0, 2 * changes[1:] / (np.ptp(scaled) or 1))
            turns = np.maximum(np.abs(angles[:-1]), np.abs(angles[1:])) * weights
        else:
            turns = np.abs(np.diff(angles))
        vertices.pop(1 + int(np.argmin(turns)))
    return np.asarray(vertices)


def fit_sequentially(years, values, vertices):
    """Fit continuous segments using the lower-error endpoint or regression model."""
    years, values = np.asarray(years, dtype=float), np.asarray(values, dtype=float)
    fitted = np.empty_like(values)
    anchor = None
    for left, right in zip(vertices, vertices[1:]):
        window = slice(left, right + 1)
        times, observations = years[window], values[window]
        starting_value = observations[0] if anchor is None else anchor
        time = times - times[0]
        endpoint_line = starting_value + ((observations[-1] - starting_value) / time[-1]) * time
        regression = linear_fit(times, observations, anchor)
        candidate = min((endpoint_line, regression), key=lambda fit: np.cumsum((observations - fit) ** 2)[-1])
        fitted[window] = candidate
        anchor = candidate[-1]
    return fitted


def fit_jointly(years, values, vertices):
    """Solve the fixed-knot continuous piecewise-linear least squares problem."""
    basis = np.empty((len(years), len(vertices)))
    knots = years[vertices]
    for index in range(len(vertices)):
        unit = np.zeros(len(vertices))
        unit[index] = 1
        basis[:, index] = np.interp(years, knots, unit)
    return basis @ np.linalg.lstsq(basis, values, rcond=None)[0]


def model_probability(values, fitted, vertices):
    """Score the trajectory against a constant mean using an F statistic."""
    rss = np.sum((values - fitted) ** 2)
    total = np.sum((values - values.mean()) ** 2)
    model_df = 2 * (len(vertices) - 1)
    residual_df = len(values) - model_df - 1
    if rss >= total or residual_df <= 0:
        return 0.0, 1.0
    if rss == 0:
        return np.inf, 0.0
    statistic = ((total - rss) / model_df) / (rss / residual_df)
    probability = fdtrc(model_df, residual_df, statistic)
    return statistic, float(1 - np.float32(1 - probability))


def model_ladder(years, values, vertices, fit, recovery_threshold):
    """Refit successively smaller trajectories, removing rapid recoveries first."""
    models = []
    observations = values
    while True:
        fitted = fit(years, observations, vertices)
        vertex_values = fitted[vertices]
        spacing = np.diff(vertices) if fit is fit_jointly else np.diff(years[vertices])
        slopes = np.diff(vertex_values) / spacing
        value_range = np.ptp(vertex_values)
        excessive = np.flatnonzero(-slopes > recovery_threshold * value_range) if value_range else []
        statistic, probability = model_probability(observations, fitted, vertices)
        models.append((vertices, fitted.copy(), probability, statistic, not len(excessive)))
        if len(vertices) == 2:
            return models
        violations = excessive[slopes[excessive] != -1] if len(excessive) else excessive
        if fit is not fit_jointly and len(violations):
            remove = 1 + violations[np.argmin(slopes[violations])]
            index = vertices[remove]
            if remove < len(vertices) - 1:
                observations[index] = np.interp(years[index], years[[index - 1, index + 1]],
                                                observations[[index - 1, index + 1]])
                vertices = np.delete(vertices, remove)
                continue
            observations[index] = observations[index - 1]
            fitted[index] = observations[index]
        errors = []
        for left, right in zip(vertices, vertices[2:]):
            window = slice(left, right + 1)
            merged = np.interp(years[window], years[[left, right]], fitted[[left, right]])
            errors.append(np.sum((observations[window] - merged) ** 2) / (years[right] - years[left]))
        vertices = np.delete(vertices, int(np.argmin(errors)) + 1)


def select_model(models, best_model_proportion, joint):
    probabilities = np.array([model[2] for model in models])
    for _ in range(len(models) + 1):
        cutoff = (2 - best_model_proportion) * probabilities.min()
        eligible = np.flatnonzero(probabilities <= cutoff)
        if not len(eligible):
            return None if joint else min(models, key=lambda model: model[3])
        index = eligible[0]
        if models[index][4]:
            return models[index]
        probabilities[index] = 1.0
    return None


def extend_edge(indices, values, edge, maximum_count):
    front = edge < indices[0]
    if front:
        indices, values = np.r_[edge, indices], np.r_[values[0], values]
    else:
        indices, values = np.r_[indices, edge], np.r_[values, values[-1]]
    if len(indices) > maximum_count:
        rounded = np.trunc(values)
        differences = np.diff(rounded)
        angles = np.abs(np.arctan(differences / np.diff(indices)))
        weight = np.maximum(0, 2 * differences[1:] / (np.ptp(rounded) or 1))
        if not front:
            weight = np.trunc(weight)
        weakest = 1 + np.argmin(np.maximum(angles[:-1], angles[1:]) * (1 + weight))
        indices, values = np.delete(indices, weakest), np.delete(values, weakest)
    return indices, values


def fit_trajectory(years, values, max_segments=6, modifier=-1.0, spike_threshold=0.9,
                   recovery_threshold=0.25, pval_threshold=0.05, best_model_proportion=0.75,
                   vertex_count_overshoot=3, min_observations_needed=6):
    """Fit a paper-based LandTrendr trajectory and return years and fitted values."""
    years, values = np.asarray(years), np.asarray(values, dtype=float)
    if (years.ndim != 1 or years.shape != values.shape or not np.isfinite(years).all()
            or np.any(np.diff(years) <= 0) or modifier not in (-1, 1)):
        raise ValueError("Expected aligned observations, increasing years and direction ±1")
    if min_observations_needed < 3:
        raise ValueError("Trajectory fitting requires at least three observations")
    valid = np.isfinite(values)
    if valid.sum() < min_observations_needed:
        return years[valid], values[valid]
    time = years[valid]
    signal = dampen_spikes(values[valid], spike_threshold) * modifier
    vertices = propose_vertices(time, signal, max_segments, vertex_count_overshoot, idl_rules=True)
    selected = None
    for fit in (fit_sequentially, fit_jointly):
        models = model_ladder(time, signal, vertices, fit, recovery_threshold)
        selected = select_model(models, best_model_proportion, fit is fit_jointly)
        if selected is not None and selected[2] <= pval_threshold:
            break
    if selected is None or selected[2] > pval_threshold:
        return years[[0, -1]], np.full(2, signal.mean() * modifier)
    knots, fitted = selected[:2]
    indices, vertex_values = np.flatnonzero(valid)[knots], fitted[knots]
    if indices[0] > 0:
        indices, vertex_values = extend_edge(indices, vertex_values, 0, max_segments + 1)
    if indices[-1] < len(years) - 1:
        indices, vertex_values = extend_edge(indices, vertex_values, len(years) - 1, max_segments + 1)
    return years[indices], vertex_values * modifier
