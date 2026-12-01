from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pytesseract
from PIL import Image
from pytesseract import Output
from pytesseract.pytesseract import TesseractNotFoundError

from calibration import Point


@dataclass(frozen=True)
class DetectedSeries:
    color: str
    hue: int | None
    points: tuple[Point, ...]
    is_continuous: bool = False


def _axis_fractions(
    image_size: tuple[int, int],
    calibration_points: Mapping[str, Point],
) -> tuple[np.ndarray, np.ndarray, Point, Point]:
    width, height = image_size
    x_start = calibration_points["x_start"]
    x_end = calibration_points["x_end"]
    y_start = calibration_points["y_start"]
    y_end = calibration_points["y_end"]
    x_vector = (x_end[0] - x_start[0], x_end[1] - x_start[1])
    y_vector = (y_end[0] - y_start[0], y_end[1] - y_start[1])
    determinant = x_vector[0] * y_vector[1] - x_vector[1] * y_vector[0]
    if determinant == 0:
        raise ValueError(
            "the x- and y-axis reference directions must not be parallel"
        )

    y_coordinates, x_coordinates = np.indices((height, width))
    x_delta = x_coordinates - x_start[0]
    y_delta = y_coordinates - y_start[1]
    x_fraction = (
        x_delta * y_vector[1] - y_vector[0] * y_delta
    ) / determinant
    y_fraction = (
        x_vector[0] * y_delta - x_delta * x_vector[1]
    ) / determinant
    return x_fraction, y_fraction, x_vector, y_vector


def _hue_distance(hues: np.ndarray, hue: int) -> np.ndarray:
    delta = (hues.astype(np.int16) - hue) % 256
    return np.minimum(delta, (-delta) % 256)


def _hue_peaks(hues: np.ndarray, mask: np.ndarray) -> list[int]:
    histogram = np.bincount(hues[mask], minlength=256).astype(np.int64)
    smoothed = sum(np.roll(histogram, offset) for offset in range(-4, 5))
    threshold = max(6, int(mask.sum() * 0.002))
    peak_indexes = np.flatnonzero(
        (smoothed >= np.roll(smoothed, 1))
        & (smoothed >= np.roll(smoothed, -1))
        & (smoothed >= threshold)
    )
    peak_indexes = sorted(peak_indexes, key=lambda hue: smoothed[hue], reverse=True)

    peaks: list[int] = []
    for hue in peak_indexes:
        if all(
            min((hue - existing) % 256, (existing - hue) % 256) > 10
            for existing in peaks
        ):
            peaks.append(int(hue))
        if len(peaks) == 8:
            break
    return peaks


def _upper_plot_boundary_fraction(
    hsv: np.ndarray,
    x_fraction: np.ndarray,
    y_fraction: np.ndarray,
    x_margin: float,
    y_margin: float,
    x_axis_length: float,
    y_axis_length: float,
) -> float | None:
    x_inside = (x_fraction >= x_margin) & (x_fraction <= 1 - x_margin)
    dark_neutral = (hsv[:, :, 1] <= 35) & (hsv[:, :, 2] <= 150)
    candidates = x_inside & dark_neutral & (y_fraction > 1 + y_margin)
    if not candidates.any():
        return None

    y_bins = np.rint(y_fraction * y_axis_length).astype(int)
    counts = np.bincount(y_bins[candidates])
    support = np.convolve(counts, np.ones(3, dtype=np.int64), mode="same")
    bin_fractions = np.arange(len(support)) / y_axis_length
    boundary_bins = np.flatnonzero(
        (support >= x_axis_length * 0.55)
        & (bin_fractions > 1 + y_margin)
    )
    if len(boundary_bins) == 0:
        return None
    return float(bin_fractions[boundary_bins[-1]])


def _right_plot_boundary_fraction(
    hsv: np.ndarray,
    x_fraction: np.ndarray,
    y_fraction: np.ndarray,
    x_margin: float,
    y_margin: float,
    x_axis_length: float,
    y_axis_length: float,
    y_upper_bound: float,
) -> float | None:
    y_inside = (y_fraction >= y_margin) & (
        y_fraction <= y_upper_bound + y_margin
    )
    dark_neutral = (hsv[:, :, 1] <= 35) & (hsv[:, :, 2] <= 150)
    candidates = y_inside & dark_neutral & (x_fraction > 1 + x_margin)
    if not candidates.any():
        return None

    x_bins = np.rint(x_fraction * x_axis_length).astype(int)
    counts = np.bincount(x_bins[candidates])
    support = np.convolve(counts, np.ones(3, dtype=np.int64), mode="same")
    bin_fractions = np.arange(len(support)) / x_axis_length
    boundary_bins = np.flatnonzero(
        (support >= y_axis_length * 0.55)
        & (bin_fractions > 1 + x_margin)
    )
    if len(boundary_bins) == 0:
        return None
    return float(bin_fractions[boundary_bins[-1]])


def _grayscale_peaks(
    values: np.ndarray,
    mask: np.ndarray,
) -> tuple[int | None, list[int]]:
    histogram = np.bincount(values[mask], minlength=256).astype(np.int64)
    if not histogram.any():
        return None, []

    background = int(np.argmax(histogram))
    histogram[
        max(0, background - 3) : min(256, background + 4)
    ] = 0
    smoothed = np.convolve(histogram, np.ones(9, dtype=np.int64), mode="same")
    threshold = max(6, int(mask.sum() * 0.002))
    peak_indexes = np.flatnonzero(
        (smoothed >= np.r_[0, smoothed[:-1]])
        & (smoothed >= np.r_[smoothed[1:], 0])
        & (smoothed >= threshold)
    )
    peak_indexes = sorted(
        peak_indexes, key=lambda value: smoothed[value], reverse=True
    )

    peaks: list[int] = []
    for value in peak_indexes:
        if all(abs(int(value) - existing) > 16 for existing in peaks):
            peaks.append(int(value))
        if len(peaks) == 8:
            break
    return background, peaks


def _plot_interior_mask(
    image_size: tuple[int, int],
    calibration_points: Mapping[str, Point],
    hsv: np.ndarray | None = None,
    margin: float = 3,
) -> np.ndarray:
    x_fraction, y_fraction, x_vector, y_vector = _axis_fractions(
        image_size, calibration_points
    )
    x_margin = margin / max(np.hypot(*x_vector), 1)
    y_margin = margin / max(np.hypot(*y_vector), 1)
    y_upper_bound = 1 - y_margin
    x_upper_bound = 1 - x_margin
    if hsv is not None:
        upper_plot_boundary = _upper_plot_boundary_fraction(
            hsv,
            x_fraction,
            y_fraction,
            x_margin,
            y_margin,
            np.hypot(*x_vector),
            np.hypot(*y_vector),
        )
        if upper_plot_boundary is not None:
            y_upper_bound = max(
                y_upper_bound, upper_plot_boundary - y_margin
            )
        right_plot_boundary = _right_plot_boundary_fraction(
            hsv,
            x_fraction,
            y_fraction,
            x_margin,
            y_margin,
            np.hypot(*x_vector),
            np.hypot(*y_vector),
            y_upper_bound,
        )
        if right_plot_boundary is not None:
            x_upper_bound = max(
                x_upper_bound, right_plot_boundary - x_margin
            )

    return (
        (x_fraction >= x_margin)
        & (x_fraction <= x_upper_bound)
        & (y_fraction >= y_margin)
        & (y_fraction <= y_upper_bound)
    )


def _line_bands(
    mask: np.ndarray,
    region: np.ndarray,
    axis: int,
    minimum_span: float,
) -> list[tuple[int, int]]:
    region_spans = region.sum(axis=axis)
    line_spans = mask.sum(axis=axis)
    active = np.flatnonzero(
        (region_spans >= minimum_span * 0.5)
        & (line_spans >= region_spans * 0.35)
    )
    if len(active) == 0:
        return []

    split_indexes = np.flatnonzero(np.diff(active) > 1) + 1
    return [
        (int(band[0]), int(band[-1]))
        for band in np.split(active, split_indexes)
    ]


def _has_regular_spacing(bands: list[tuple[int, int]]) -> bool:
    if len(bands) >= 4:
        return True
    if len(bands) < 3:
        return False

    centers = np.array([(start + end) / 2 for start, end in bands])
    spacings = np.diff(centers)
    typical_spacing = float(np.median(spacings))
    tolerance = max(3, typical_spacing * 0.4)
    return typical_spacing >= 4 and bool(
        np.all(np.abs(spacings - typical_spacing) <= tolerance)
    )


def _remove_grid_lines(
    mask: np.ndarray,
    region: np.ndarray,
    plot_width: float,
    plot_height: float,
) -> np.ndarray:
    horizontal_bands = _line_bands(mask, region, axis=1, minimum_span=plot_width)
    vertical_bands = _line_bands(mask, region, axis=0, minimum_span=plot_height)
    remove_horizontal = _has_regular_spacing(horizontal_bands)
    remove_vertical = _has_regular_spacing(vertical_bands)
    if not remove_horizontal and not remove_vertical:
        return mask

    filtered = mask.copy()
    if remove_horizontal:
        for start, end in horizontal_bands:
            filtered[start : end + 1, :] = False
    if remove_vertical:
        for start, end in vertical_bands:
            filtered[:, start : end + 1] = False
    return filtered


def _mask_components(
    mask: np.ndarray,
) -> list[list[tuple[int, int, int, int, int]]]:
    parents: list[int] = []
    runs: list[tuple[int, int, int, int, int]] = []
    previous_column: list[tuple[int, int, int]] = []
    previous_x: int | None = None

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for x_value in np.flatnonzero(mask.any(axis=0)):
        x = int(x_value)
        if previous_x is None or x != previous_x + 1:
            previous_column = []
        y_values = np.flatnonzero(mask[:, x])
        split_indexes = np.flatnonzero(np.diff(y_values) > 1) + 1
        for segment in np.split(y_values, split_indexes):
            y_min = int(segment[0])
            y_max = int(segment[-1])
            run_index = len(runs)
            runs.append((int(x), y_min, y_max, len(segment), int(segment.sum())))
            parents.append(run_index)
            for previous_index, previous_min, previous_max in previous_column:
                if y_min <= previous_max + 2 and y_max >= previous_min - 2:
                    union(run_index, previous_index)
        current_start = len(runs) - len(split_indexes) - 1
        previous_column = [
            (index, runs[index][1], runs[index][2])
            for index in range(current_start, len(runs))
        ]
        previous_x = x

    components: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for index, run in enumerate(runs):
        components.setdefault(find(index), []).append(run)

    return list(components.values())


def _remove_small_components(mask: np.ndarray) -> np.ndarray:
    filtered = np.zeros_like(mask)
    for component in _mask_components(mask):
        if sum(run[3] for run in component) < 6:
            continue
        for x, y_min, y_max, _, _ in component:
            filtered[y_min : y_max + 1, x] = True
    return filtered


def _split_components_by_shade(
    mask: np.ndarray,
    hsv: np.ndarray,
) -> list[np.ndarray]:
    groups: list[tuple[np.ndarray, float, float, int]] = []
    for component in _mask_components(mask):
        pixel_count = sum(run[3] for run in component)
        if pixel_count < 6:
            continue
        component_mask = np.zeros_like(mask)
        for x, y_min, y_max, _, _ in component:
            component_mask[y_min : y_max + 1, x] = True
        pixels = hsv[component_mask]
        mean_saturation = float(np.mean(pixels[:, 1]))
        mean_value = float(np.mean(pixels[:, 2]))

        matching_groups = [
            index
            for index, (_, saturation, value, _) in enumerate(groups)
            if abs(mean_saturation - saturation) <= 32
            and abs(mean_value - value) <= 28
        ]
        if not matching_groups:
            groups.append(
                (component_mask, mean_saturation, mean_value, pixel_count)
            )
            continue

        group_index = min(
            matching_groups,
            key=lambda index: (
                (mean_saturation - groups[index][1]) ** 2
                + (mean_value - groups[index][2]) ** 2
            ),
        )
        group_mask, group_saturation, group_value, previous_count = groups[
            group_index
        ]
        total_count = previous_count + pixel_count
        group_saturation = (
            group_saturation * previous_count
            + mean_saturation * pixel_count
        ) / total_count
        group_value = (
            group_value * previous_count
            + mean_value * pixel_count
        ) / total_count
        group_mask |= component_mask
        groups[group_index] = (
            group_mask,
            group_saturation,
            group_value,
            total_count,
        )

    return [group[0] for group in groups]


def _merge_adjacent_shade_series(
    series: Sequence[DetectedSeries],
    plot_width: int,
) -> list[DetectedSeries]:
    ordered = sorted(
        series,
        key=lambda item: min(point[0] for point in item.points),
    )
    merged: list[DetectedSeries] = []
    max_gap = max(4, round(plot_width * 0.03))
    for candidate in ordered:
        if not merged:
            merged.append(candidate)
            continue
        previous = merged[-1]
        previous_runs = _point_runs(previous.points)
        candidate_runs = _point_runs(candidate.points)
        joins = previous.hue == candidate.hue and any(
            _point_runs_join(previous_run, candidate_run, max_gap)
            for previous_run in previous_runs
            for candidate_run in candidate_runs
        )
        if previous.is_continuous and candidate.is_continuous and joins:
            merged[-1] = DetectedSeries(
                color=previous.color,
                hue=previous.hue,
                points=tuple(
                    sorted(
                        previous.points + candidate.points,
                        key=lambda point: point[0],
                    )
                ),
                is_continuous=True,
            )
        else:
            merged.append(candidate)
    return merged


def _point_runs(
    points: Sequence[Point],
) -> list[tuple[Point, Point]]:
    ordered = sorted(points, key=lambda point: point[0])
    runs = []
    start = previous = ordered[0]
    for point in ordered[1:]:
        if point[0] - previous[0] > 1:
            runs.append((start, previous))
            start = point
        previous = point
    runs.append((start, previous))
    return runs


def _point_runs_join(
    first_run: tuple[Point, Point],
    second_run: tuple[Point, Point],
    max_gap: int,
) -> bool:
    if first_run[1][0] < second_run[0][0]:
        left, right = first_run[1], second_run[0]
    elif second_run[1][0] < first_run[0][0]:
        left, right = second_run[1], first_run[0]
    else:
        return False
    gap = right[0] - left[0] - 1
    return 0 <= gap <= max_gap and abs(left[1] - right[1]) <= max(12, gap * 4)


def _is_boundary_scatter_artifact(
    series: DetectedSeries,
    calibration_points: Mapping[str, Point],
) -> bool:
    if series.is_continuous or len(series.points) < 5:
        return False
    origin = calibration_points["x_start"]
    x_vector = (
        calibration_points["x_end"][0] - origin[0],
        calibration_points["x_end"][1] - origin[1],
    )
    y_vector = (
        calibration_points["y_end"][0] - origin[0],
        calibration_points["y_end"][1] - origin[1],
    )
    determinant = (
        x_vector[0] * y_vector[1] - x_vector[1] * y_vector[0]
    )
    if determinant == 0:
        return False

    near_boundary = 0
    for x, y in series.points:
        x_delta = x - origin[0]
        y_delta = y - origin[1]
        x_fraction = (
            x_delta * y_vector[1] - y_vector[0] * y_delta
        ) / determinant
        y_fraction = (
            x_vector[0] * y_delta - x_delta * x_vector[1]
        ) / determinant
        if min(
            abs(x_fraction),
            abs(1 - x_fraction),
            abs(y_fraction),
            abs(1 - y_fraction),
        ) <= 0.025:
            near_boundary += 1
    return near_boundary >= max(4, round(len(series.points) * 0.6))


def _remove_legend_artifacts(
    mask: np.ndarray,
    neutral_text: np.ndarray,
    plot_width: int,
    plot_height: int,
) -> np.ndarray:
    components = _mask_components(mask)
    swatch_bounds = []
    for component in components:
        swatch_bounds.append(
            (
                min(run[0] for run in component),
                min(run[1] for run in component),
                max(run[0] for run in component),
                max(run[2] for run in component),
                sum(run[3] for run in component),
            )
        )
    label_components = _mask_components(mask | neutral_text)
    label_bounds = [
        (
            min(run[0] for run in component),
            min(run[1] for run in component),
            max(run[0] for run in component),
            max(run[2] for run in component),
            sum(run[3] for run in component),
        )
        for component in label_components
    ]

    removed_swatches: set[int] = set()
    removed_labels: set[int] = set()
    min_swatch_width = max(8, round(plot_width * 0.015))
    max_swatch_width = max(min_swatch_width, round(plot_width * 0.18))
    max_swatch_height = max(4, round(plot_height * 0.025))
    max_label_width = max(12, round(plot_width * 0.05))
    max_label_height = max(12, round(plot_height * 0.08))
    label_gap = max(8, round(plot_width * 0.025))
    max_label_extent = max(label_gap, round(plot_width * 0.3))
    label_vertical_tolerance = max(4, round(plot_height * 0.015))

    for swatch_index, (left, top, right, bottom, pixels) in enumerate(
        swatch_bounds
    ):
        swatch_width = right - left + 1
        swatch_height = bottom - top + 1
        if (
            swatch_width < min_swatch_width
            or swatch_width > max_swatch_width
            or swatch_height > max_swatch_height
            or swatch_width < swatch_height * 4
            or pixels < swatch_width * swatch_height * 0.6
        ):
            continue

        swatch_center_y = (top + bottom) / 2
        for direction in (-1, 1):
            nearby_labels = []
            for label_index, label_component_bounds in enumerate(label_bounds):
                (
                    label_left,
                    label_top,
                    label_right,
                    label_bottom,
                    label_pixels,
                ) = label_component_bounds
                label_width = label_right - label_left + 1
                label_height = label_bottom - label_top + 1
                if (
                    label_width > max_label_width
                    or label_height > max_label_height
                    or label_pixels < 3
                    or abs((label_top + label_bottom) / 2 - swatch_center_y)
                    > label_vertical_tolerance
                    or (
                        label_left <= right
                        and label_right >= left
                        and label_top <= bottom
                        and label_bottom >= top
                    )
                ):
                    continue
                if direction > 0:
                    gap = label_left - right - 1
                    if gap < 0 or gap > max_label_extent:
                        continue
                else:
                    gap = left - label_right - 1
                    if gap < 0 or gap > max_label_extent:
                        continue
                nearby_labels.append((label_index, label_left, label_right))

            nearby_labels.sort(key=lambda label: label[1], reverse=direction < 0)
            label_cluster = []
            previous_edge = right if direction > 0 else left
            for label_index, label_left, label_right in nearby_labels:
                gap = (
                    label_left - previous_edge - 1
                    if direction > 0
                    else previous_edge - label_right - 1
                )
                if gap < 0 or gap > label_gap:
                    break
                label_cluster.append(label_index)
                previous_edge = label_right if direction > 0 else label_left

            if len(label_cluster) >= 3:
                removed_swatches.add(swatch_index)
                removed_labels.update(label_cluster)
                break

    if not removed_swatches:
        return mask

    filtered = mask.copy()
    for component_index in removed_swatches:
        for x, y_min, y_max, _, _ in components[component_index]:
            filtered[y_min : y_max + 1, x] = False
    for component_index in removed_labels:
        for x, y_min, y_max, _, _ in label_components[component_index]:
            filtered[y_min : y_max + 1, x] = False
    return filtered


def _repeated_legend_mask(
    color_masks: Sequence[np.ndarray],
    x_fraction: np.ndarray,
    y_fraction: np.ndarray,
    plot_width: int,
    plot_height: int,
    x_margin: float,
    y_margin: float,
) -> np.ndarray:
    candidates = []
    min_width = max(8, round(plot_width * 0.015))
    max_width = max(min_width, round(plot_width * 0.18))
    max_height = max(4, round(plot_height * 0.025))
    for mask in color_masks:
        for component in _mask_components(mask):
            left = min(run[0] for run in component)
            top = min(run[1] for run in component)
            right = max(run[0] for run in component)
            bottom = max(run[2] for run in component)
            width = right - left + 1
            height = bottom - top + 1
            pixels = sum(run[3] for run in component)
            if (
                min_width <= width <= max_width
                and height <= max_height
                and width >= height * 4
                and pixels >= width * height * 0.6
            ):
                candidates.append(
                    (
                        float(x_fraction[(top + bottom) // 2, left]),
                        (top + bottom) / 2,
                        width,
                    )
                )

    if len(candidates) < 3:
        return np.zeros_like(x_fraction, dtype=bool)

    x_tolerance = max(6, round(plot_width * 0.02))
    row_tolerance = max(3, round(plot_height * 0.01))
    groups = []
    for left_fraction, _, width in candidates:
        group = [
            (candidate_left_fraction, center_y)
            for candidate_left_fraction, center_y, candidate_width in candidates
            if abs(candidate_left_fraction - left_fraction)
            <= x_tolerance / max(plot_width, 1)
            and abs(candidate_width - width) <= max(6, width * 0.5)
        ]
        rows = []
        for _, center_y in sorted(group, key=lambda item: item[1]):
            if not rows or center_y - rows[-1][-1] > row_tolerance:
                rows.append([center_y])
            else:
                rows[-1].append(center_y)
        row_centers = [float(np.mean(row)) for row in rows]
        if len(row_centers) < 3:
            continue
        spacings = np.diff(row_centers)
        typical_spacing = float(np.median(spacings))
        if typical_spacing < max(6, plot_height * 0.02):
            continue
        if np.any(np.abs(spacings - typical_spacing) > max(3, typical_spacing * 0.3)):
            continue
        groups.append((left_fraction, row_centers, typical_spacing))

    if not groups:
        return np.zeros_like(x_fraction, dtype=bool)

    left_fraction = min(group[0] for group in groups)
    centers = max(groups, key=lambda group: len(group[1]))[1]
    spacing = float(np.median(np.diff(centers)))
    lower_fraction = max(
        x_margin, left_fraction - 3 / max(plot_width, 1)
    )
    row_bands = np.zeros(x_fraction.shape[0], dtype=bool)
    lower_y = max(0, int(np.floor(centers[0] - spacing * 0.55)))
    upper_y = min(
        x_fraction.shape[0],
        int(np.ceil(centers[-1] + spacing * 0.55)) + 1,
    )
    row_bands[lower_y:upper_y] = True
    return (
        row_bands[:, None]
        & (x_fraction >= lower_fraction)
        & (x_fraction <= 1 - x_margin)
        & (y_fraction >= y_margin)
    )


def _framed_overlay_mask(
    color_masks: Sequence[np.ndarray],
    plot_width: int,
    plot_height: int,
    image_shape: tuple[int, int],
) -> np.ndarray:
    overlay = np.zeros(image_shape, dtype=bool)
    min_width = max(24, round(plot_width * 0.08))
    max_width = max(min_width, round(plot_width * 0.55))
    min_height = max(20, round(plot_height * 0.12))
    max_height = max(min_height, round(plot_height * 0.7))
    for mask in color_masks:
        horizontal_edges = []
        for y in np.flatnonzero(mask.any(axis=1)):
            active_x = np.flatnonzero(mask[y])
            for run in np.split(
                active_x, np.flatnonzero(np.diff(active_x) > 1) + 1
            ):
                if min_width <= len(run) <= max_width:
                    horizontal_edges.append(
                        (int(y), int(run[0]), int(run[-1]))
                    )

        for edge_index, (top, left, right) in enumerate(horizontal_edges):
            width = right - left + 1
            for bottom, lower_left, lower_right in horizontal_edges[
                edge_index + 1 :
            ]:
                height = bottom - top + 1
                if height > max_height:
                    break
                if height < min_height:
                    continue
                overlap = min(right, lower_right) - max(left, lower_left) + 1
                if overlap / min(width, lower_right - lower_left + 1) < 0.75:
                    continue
                left_support = mask[
                    top : bottom + 1,
                    max(0, left - 1) : min(mask.shape[1], left + 2),
                ].mean()
                right_support = mask[
                    top : bottom + 1,
                    max(0, right - 1) : min(mask.shape[1], right + 2),
                ].mean()
                if min(left_support, right_support) < 0.4:
                    continue
                padding = 2
                overlay[
                    max(0, top - padding) : min(
                        overlay.shape[0], bottom + padding + 1
                    ),
                    max(0, left - padding) : min(
                        overlay.shape[1], right + padding + 1
                    ),
                ] = True
    return overlay


def _scatter_centers(mask: np.ndarray) -> list[Point]:
    centers = []
    for component in _mask_components(mask):
        pixel_count = sum(run[3] for run in component)
        if pixel_count < 12:
            continue
        x_min = min(run[0] for run in component)
        x_max = max(run[0] for run in component)
        y_min = min(run[1] for run in component)
        y_max = max(run[2] for run in component)
        if pixel_count / ((x_max - x_min + 1) * (y_max - y_min + 1)) < 0.5:
            continue
        x_center = sum(run[0] * run[3] for run in component) / pixel_count
        y_center = sum(run[4] for run in component) / pixel_count
        centers.append((x_center, y_center))
    return centers


def _continuous_line_segments(
    occupied_x: np.ndarray,
    plot_width: int,
) -> list[np.ndarray]:
    max_gap = min(20, max(4, round(plot_width * 0.05)))
    split_indexes = np.flatnonzero(np.diff(occupied_x) > max_gap + 1) + 1
    segments = np.split(occupied_x, split_indexes)
    min_span = max(24, round(plot_width * 0.06))
    return [
        segment
        for segment in segments
        if len(segment) > 1 and segment[-1] - segment[0] + 1 >= min_span
    ]


def _series_from_mask(
    color_mask: np.ndarray,
    rgb_image: Image.Image,
    plot_width: int,
    hue: int | None,
) -> DetectedSeries | None:
    color_mask = _remove_small_components(color_mask)
    min_pixels = max(8, round(plot_width * 0.015))
    if int(color_mask.sum()) < min_pixels:
        return None

    occupied_x = np.flatnonzero(color_mask.any(axis=0))
    if len(occupied_x) == 0:
        return None
    candidate_segments = _continuous_line_segments(occupied_x, plot_width)
    if hue is None:
        minimum_grayscale_span = max(24, round(plot_width * 0.3))
        if candidate_segments and not any(
            segment[-1] - segment[0] + 1 >= minimum_grayscale_span
            for segment in candidate_segments
        ):
            return None
        candidate_segments = [
            segment
            for segment in candidate_segments
            if segment[-1] - segment[0] + 1 >= minimum_grayscale_span
        ]
    has_long_component = any(
        max(run[0] for run in component) - min(run[0] for run in component) + 1
        >= max(24, round(plot_width * 0.06))
        for component in _mask_components(color_mask)
        if sum(run[3] for run in component) >= 6
    )
    line_segments = []
    segment_rows = []
    for segment in candidate_segments:
        rows_by_column = [
            np.flatnonzero(color_mask[:, x])
            for x in segment
        ]
        medians = [float(np.median(rows)) for rows in rows_by_column]
        supported_pixels = sum(
            np.count_nonzero((rows >= median - 2) & (rows <= median + 2))
            for rows, median in zip(rows_by_column, medians)
        )
        total_pixels = sum(len(rows) for rows in rows_by_column)
        if has_long_component:
            minimum_coherence = 0.2
        elif hue is not None:
            minimum_coherence = 0.7
        else:
            minimum_coherence = 0.85
        if total_pixels and supported_pixels / total_pixels >= minimum_coherence:
            line_segments.append(segment)
            segment_rows.append(medians)

    if line_segments:
        points = []
        for segment, segment_y in zip(line_segments, segment_rows):
            for index in range(1, len(segment) - 1):
                if (
                    segment_y[index] < segment_y[index - 1]
                    and segment_y[index] < segment_y[index + 1]
                    and min(
                        segment_y[index - 1] - segment_y[index],
                        segment_y[index + 1] - segment_y[index],
                    )
                    >= 3
                ):
                    peak_x = int(segment[index])
                    peak_rows = np.flatnonzero(color_mask[:, peak_x])
                    segment_y[index] = min(
                        segment_y[index], float(peak_rows[0])
                    )
            points.extend(
                (float(x), float(y))
                for x, y in zip(
                    range(int(segment[0]), int(segment[-1]) + 1),
                    np.interp(
                        range(int(segment[0]), int(segment[-1]) + 1),
                        segment,
                        segment_y,
                    ),
                )
            )
    else:
        points = _scatter_centers(color_mask)
        if len(points) > max(20, plot_width // 2):
            return None
    if len(points) < 2:
        return None

    rgb_pixels = np.asarray(rgb_image)[color_mask]
    red, green, blue = np.mean(rgb_pixels, axis=0).round().astype(int)
    return DetectedSeries(
        color=f"#{red:02x}{green:02x}{blue:02x}",
        hue=hue,
        points=tuple(points),
        is_continuous=bool(line_segments),
    )


def detect_color_series(
    image: Image.Image,
    calibration_points: Mapping[str, Point],
) -> list[DetectedSeries]:
    rgb_image = image.convert("RGB")
    hsv = np.asarray(rgb_image.convert("HSV"))
    interior = _plot_interior_mask(
        rgb_image.size, calibration_points, hsv=hsv
    )
    hues = hsv[:, :, 0]
    saturated = interior & (hsv[:, :, 1] >= 20) & (hsv[:, :, 2] >= 40)
    peaks = _hue_peaks(hues, saturated)
    values = hsv[:, :, 2]
    neutral = interior & (hsv[:, :, 1] <= 12)
    neutral_text = interior & (hsv[:, :, 1] <= 30) & (values <= 220)
    plot_width = max(
        1,
        max(point[0] for point in calibration_points.values())
        - min(point[0] for point in calibration_points.values()),
    )
    plot_height = max(
        1,
        max(point[1] for point in calibration_points.values())
        - min(point[1] for point in calibration_points.values()),
    )
    x_fraction, y_fraction, x_vector, y_vector = _axis_fractions(
        rgb_image.size, calibration_points
    )
    x_margin = 3 / max(np.hypot(*x_vector), 1)
    y_margin = 3 / max(np.hypot(*y_vector), 1)

    color_masks = [
        _remove_grid_lines(
            saturated & (_hue_distance(hues, hue) <= 8),
            interior,
            plot_width,
            plot_height,
        )
        for hue in peaks
    ]
    overlay_mask = _framed_overlay_mask(
        color_masks,
        plot_width,
        plot_height,
        (rgb_image.height, rgb_image.width),
    )
    interior &= ~overlay_mask
    saturated &= ~overlay_mask
    neutral &= ~overlay_mask
    neutral_text &= ~overlay_mask
    for color_mask in color_masks:
        color_mask &= ~overlay_mask

    legend_mask = _repeated_legend_mask(
        color_masks,
        x_fraction,
        y_fraction,
        plot_width,
        plot_height,
        x_margin,
        y_margin,
    )
    interior &= ~legend_mask
    saturated &= ~legend_mask
    neutral &= ~legend_mask
    neutral_text &= ~legend_mask
    grayscale_background, grayscale_peaks = _grayscale_peaks(values, neutral)
    detected: list[DetectedSeries] = []

    for hue, color_mask in zip(peaks, color_masks):
        color_mask &= ~legend_mask
        color_mask = _remove_legend_artifacts(
            color_mask, neutral_text, plot_width, plot_height
        )
        hue_series = []
        for shade_mask in _split_components_by_shade(color_mask, hsv):
            series = _series_from_mask(
                shade_mask, rgb_image, plot_width, hue
            )
            if series is not None:
                hue_series.append(series)
        detected.extend(_merge_adjacent_shade_series(hue_series, plot_width))

    if grayscale_background is not None:
        for value in grayscale_peaks:
            tolerance = min(
                10,
                max(2, abs(value - grayscale_background) // 2),
            )
            color_mask = _remove_grid_lines(
                neutral & (np.abs(values.astype(np.int16) - value) <= tolerance),
                interior,
                plot_width,
                plot_height,
            )
            series = _series_from_mask(color_mask, rgb_image, plot_width, None)
            if series is not None:
                detected.append(series)

    if any(series.is_continuous for series in detected):
        detected = [series for series in detected if len(series.points) > 2]

    detected = [
        series
        for series in detected
        if not _is_boundary_scatter_artifact(series, calibration_points)
    ]
    return detected


def read_legend_names(
    image: Image.Image,
    series: Sequence[DetectedSeries],
) -> tuple[dict[int, str], bool]:
    try:
        text_data = pytesseract.image_to_data(
            image.convert("RGB"),
            output_type=Output.DICT,
            config="--psm 11",
        )
    except TesseractNotFoundError:
        return {}, False

    lines: dict[tuple[int, int, int], list[tuple[str, int, int, int, int]]] = {}
    for index, text in enumerate(text_data["text"]):
        text = text.strip()
        if not text or float(text_data["conf"][index]) < 25:
            continue
        line_key = (
            int(text_data["block_num"][index]),
            int(text_data["par_num"][index]),
            int(text_data["line_num"][index]),
        )
        lines.setdefault(line_key, []).append(
            (
                text,
                int(text_data["left"][index]),
                int(text_data["top"][index]),
                int(text_data["width"][index]),
                int(text_data["height"][index]),
            )
        )

    hsv = np.asarray(image.convert("HSV"))
    names: dict[int, str] = {}
    for line in lines.values():
        name = " ".join(word[0] for word in line).strip()
        left = min(word[1] for word in line)
        top = min(word[2] for word in line)
        right = max(word[1] + word[3] for word in line)
        bottom = max(word[2] + word[4] for word in line)
        padding = max(8, (bottom - top) // 2)
        swatch_region = hsv[
            max(0, top - padding) : min(hsv.shape[0], bottom + padding),
            max(0, left - 80) : left,
        ]
        if swatch_region.size == 0:
            continue
        swatch_hues = swatch_region[:, :, 0]
        swatch_saturated = (swatch_region[:, :, 1] >= 20) & (
            swatch_region[:, :, 2] >= 40
        )
        matches = [
            int(
                (
                    (
                        swatch_saturated
                        & (_hue_distance(swatch_hues, candidate.hue) <= 8)
                    )
                    if candidate.hue is not None
                    else (
                        (swatch_region[:, :, 1] <= 12)
                        & (
                            np.abs(
                                swatch_region[:, :, 2].astype(np.int16)
                                - int(candidate.color[1:3], 16)
                            )
                            <= 25
                        )
                    )
                ).sum()
            )
            for candidate in series
        ]
        if matches and max(matches) >= 5:
            candidate_index = int(np.argmax(matches))
            names.setdefault(candidate_index, name)
    return names, True
