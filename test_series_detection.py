import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pytesseract.pytesseract import TesseractNotFoundError

from series_detection import DetectedSeries, detect_color_series, read_legend_names


class DetectColorSeriesTests(unittest.TestCase):
    def setUp(self):
        self.calibration_points = {
            "x_start": (20, 120),
            "x_end": (180, 120),
            "y_start": (20, 120),
            "y_end": (20, 20),
        }

    def test_detects_two_distinct_colored_lines(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        draw.line((30, 55, 170, 55), fill="red", width=2)
        draw.line((30, 90, 170, 90), fill="blue", width=2)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 2)
        self.assertTrue(all(len(item.points) > 100 for item in series))
        self.assertEqual(
            {item.points[0][1] for item in series},
            {55.5, 90.5},
        )

    def test_ignores_a_colored_legend_swatch_and_label(self):
        calibration_points = {
            "x_start": (30, 210),
            "x_end": (290, 210),
            "y_start": (30, 210),
            "y_end": (30, 30),
        }
        for label_color in ("#00aa00", "#111111"):
            with self.subTest(label_color=label_color):
                image = Image.new("RGB", (320, 240), "white")
                draw = ImageDraw.Draw(image)
                draw.line((35, 100, 285, 120), fill="red", width=3)
                draw.line((35, 170, 285, 150), fill="blue", width=3)
                draw.line((210, 55, 235, 55), fill="#00aa00", width=3)
                draw.text((240, 47), "Legend", fill=label_color)

                series = detect_color_series(image, calibration_points)

                self.assertEqual(
                    {item.color for item in series},
                    {"#ff0000", "#0000ff"},
                )

    def test_keeps_a_short_colored_trace_without_legend_text(self):
        image = Image.new("RGB", (200, 140), "white")
        ImageDraw.Draw(image).line((70, 55, 96, 55), fill="#00aa00", width=3)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual([item.color for item in series], ["#00aa00"])

    def test_ignores_multiple_legend_rows_without_spiking_the_traces(self):
        image = Image.new("RGB", (420, 300), "white")
        draw = ImageDraw.Draw(image)
        calibration_points = {
            "x_start": (30, 270),
            "x_end": (390, 270),
            "y_start": (30, 270),
            "y_end": (30, 30),
        }
        entries = (
            ("#1f77b4", 160),
            ("#ff7f0e", 180),
            ("#2ca02c", 200),
            ("#d62728", 220),
        )
        for index, (color, trace_y) in enumerate(entries):
            draw.line((35, trace_y, 385, trace_y), fill=color, width=3)
            legend_y = 60 + index * 20
            draw.line((250, legend_y, 285, legend_y), fill=color, width=3)
            draw.text((294, legend_y - 6), f"Series {index + 1}", fill="#222222")

        series = detect_color_series(image, calibration_points)

        self.assertEqual({item.color for item in series}, {color for color, _ in entries})
        for color, trace_y in entries:
            detected = next(item for item in series if item.color == color)
            points_in_legend = [
                y for x, y in detected.points if 250 <= x <= 285
            ]
            self.assertTrue(points_in_legend)
            self.assertTrue(
                all(abs(y - trace_y) <= 1 for y in points_in_legend)
            )
            points_in_label_rows = [
                (x, y)
                for x, y in detected.points
                if x >= 250 and any(
                    abs(y - (60 + index * 20)) <= 8
                    for index in range(len(entries))
                )
            ]
            self.assertEqual(points_in_label_rows, [])

    def test_detects_a_trace_inside_a_slightly_skewed_plot(self):
        image = Image.new("RGB", (220, 180), "white")
        calibration_points = {
            "x_start": (30, 140),
            "x_end": (190, 155),
            "y_start": (30, 140),
            "y_end": (42, 30),
        }
        coordinates = []
        for x_fraction in np.linspace(0.1, 0.9, 40):
            y_fraction = 0.45 + 0.2 * np.sin(x_fraction * 2 * np.pi)
            x = 30 + 160 * x_fraction + 12 * y_fraction
            y = 140 + 15 * x_fraction - 110 * y_fraction
            coordinates.append((round(x), round(y)))
        ImageDraw.Draw(image).line(coordinates, fill="red", width=3)

        series = detect_color_series(image, calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#ff0000")
        self.assertTrue(series[0].is_continuous)

    def test_uses_y_axis_origin_when_clipping_gray_artifacts(self):
        image = Image.new("RGB", (200, 180), "white")
        calibration_points = {
            "x_start": (20, 160),
            "x_end": (180, 160),
            "y_start": (20, 120),
            "y_end": (20, 20),
        }
        draw = ImageDraw.Draw(image)
        draw.line((30, 75, 170, 80), fill="#0000ff", width=3)
        draw.line((25, 155, 175, 155), fill="#dddddd", width=2)

        series = detect_color_series(image, calibration_points)

        self.assertEqual([item.color for item in series], ["#0000ff"])

    def test_detects_data_above_y_reference_up_to_plot_border(self):
        image = Image.new("RGB", (240, 180), "white")
        draw = ImageDraw.Draw(image)
        draw.text((80, 5), "Graph title", fill="black")
        draw.line((30, 30, 210, 30), fill="#333333", width=2)
        draw.line((35, 75, 205, 50), fill="blue", width=4)
        calibration_points = {
            "x_start": (30, 140),
            "x_end": (210, 140),
            "y_start": (30, 140),
            "y_end": (30, 90),
        }

        series = detect_color_series(image, calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#0000ff")
        self.assertLess(min(y for _, y in series[0].points), 90)

    def test_detects_data_after_x_reference_up_to_plot_border(self):
        image = Image.new("RGB", (240, 180), "white")
        draw = ImageDraw.Draw(image)
        draw.line((180, 30, 180, 140), fill="#333333", width=2)
        draw.line((35, 85, 175, 65), fill="blue", width=4)
        calibration_points = {
            "x_start": (30, 140),
            "x_end": (140, 140),
            "y_start": (30, 140),
            "y_end": (30, 30),
        }

        series = detect_color_series(image, calibration_points)

        self.assertEqual(len(series), 1)
        self.assertGreater(max(x for x, _ in series[0].points), 140)
        self.assertAlmostEqual(max(x for x, _ in series[0].points), 175)

    def test_does_not_extend_after_x_reference_without_plot_border(self):
        image = Image.new("RGB", (240, 180), "white")
        ImageDraw.Draw(image).line((35, 85, 175, 65), fill="blue", width=4)
        calibration_points = {
            "x_start": (30, 140),
            "x_end": (140, 140),
            "y_start": (30, 140),
            "y_end": (30, 30),
        }

        series = detect_color_series(image, calibration_points)

        self.assertEqual(len(series), 1)
        self.assertLess(max(x for x, _ in series[0].points), 140)

    def test_does_not_extend_above_y_reference_without_plot_border(self):
        image = Image.new("RGB", (240, 180), "white")
        ImageDraw.Draw(image).line((35, 75, 205, 50), fill="blue", width=4)
        calibration_points = {
            "x_start": (30, 140),
            "x_end": (210, 140),
            "y_start": (30, 140),
            "y_end": (30, 90),
        }

        self.assertEqual(detect_color_series(image, calibration_points), [])

    def test_separates_same_hue_traces_with_different_shades(self):
        image = Image.new("RGB", (220, 150), "white")
        draw = ImageDraw.Draw(image)
        draw.line((25, 40, 195, 40), fill="#376fbe", width=3)
        draw.line((25, 95, 195, 95), fill="#79a7ec", width=3)
        calibration_points = {
            "x_start": (20, 125),
            "x_end": (200, 125),
            "y_start": (20, 125),
            "y_end": (20, 20),
        }

        series = detect_color_series(image, calibration_points)

        self.assertEqual(len(series), 2)
        self.assertEqual(
            {round(min(y for _, y in item.points)) for item in series},
            {40, 95},
        )

    def test_rejoins_a_trace_when_its_shade_changes(self):
        image = Image.new("RGB", (220, 150), "white")
        draw = ImageDraw.Draw(image)
        draw.line((25, 70, 100, 70), fill="#376fbe", width=3)
        draw.line((103, 70, 195, 70), fill="#79a7ec", width=3)
        calibration_points = {
            "x_start": (20, 125),
            "x_end": (200, 125),
            "y_start": (20, 125),
            "y_end": (20, 20),
        }

        series = detect_color_series(image, calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(min(x for x, _ in series[0].points), 25)
        self.assertEqual(max(x for x, _ in series[0].points), 195)

    def test_ignores_a_framed_tooltip_overlay(self):
        image = Image.new("RGB", (480, 340), "white")
        draw = ImageDraw.Draw(image)
        calibration_points = {
            "x_start": (30, 300),
            "x_end": (450, 300),
            "y_start": (30, 300),
            "y_end": (30, 40),
        }
        traces = (
            ([(35, 180), (100, 160), (180, 200), (260, 120), (440, 170)], "#ef476f"),
            ([(35, 230), (120, 245), (220, 210), (320, 240), (440, 220)], "#2ca66f"),
            ([(35, 270), (100, 250), (180, 280), (290, 250), (440, 265)], "#a855d8"),
            ([(35, 100), (120, 130), (220, 90), (320, 105), (440, 60)], "#376fbe"),
        )
        for points, color in traces:
            draw.line(points, fill=color, width=5)
        draw.rectangle((90, 75, 220, 165), outline="#ef476f", width=3)
        draw.text((100, 85), "Apr 2025", fill="#555555")
        draw.text((100, 105), "Bug: 20", fill="#ef476f")
        draw.text((100, 125), "Data task: 10", fill="#2ca66f")
        draw.text((100, 145), "Story: 27", fill="#376fbe")

        series = detect_color_series(image, calibration_points)

        self.assertEqual(len(series), 4)
        self.assertTrue(all(item.is_continuous for item in series))

    def test_ignores_colored_axes_at_the_plot_boundary(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        draw.line((20, 20, 20, 120), fill="red", width=2)
        draw.line((20, 120, 180, 120), fill="red", width=2)
        draw.line((30, 55, 170, 55), fill="blue", width=2)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#0000ff")

    def test_ignores_grayscale_sensor_noise_around_a_colored_trace(self):
        rng = np.random.default_rng(20261130)
        pixels = np.full((140, 200, 3), 255, dtype=np.uint8)
        noise = rng.normal(0, 20, size=(94, 154, 1))
        pixels[23:117, 23:177] = np.clip(255 + noise, 0, 255).astype(
            np.uint8
        )
        image = Image.fromarray(pixels)
        ImageDraw.Draw(image).line((30, 55, 170, 80), fill="blue", width=3)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual([item.color for item in series], ["#0000ff"])
        self.assertTrue(series[0].is_continuous)

    def test_ignores_salt_and_pepper_noise_around_a_colored_trace(self):
        rng = np.random.default_rng(20261130)
        pixels = np.full((140, 200, 3), 255, dtype=np.uint8)
        count = round(94 * 154 * 0.15)
        selected = rng.choice(94 * 154, count, replace=False)
        y_coordinates, x_coordinates = np.unravel_index(selected, (94, 154))
        values = rng.choice([0, 128], size=count)
        pixels[y_coordinates + 23, x_coordinates + 23] = values[:, None]
        image = Image.fromarray(pixels)
        ImageDraw.Draw(image).line((30, 55, 170, 80), fill="blue", width=3)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual([item.color for item in series], ["#0000ff"])
        self.assertTrue(series[0].is_continuous)

    def test_ignores_colored_speckles_around_a_colored_trace(self):
        rng = np.random.default_rng(20261130)
        pixels = np.full((140, 200, 3), 255, dtype=np.uint8)
        y_coordinates, x_coordinates = np.indices((94, 154))
        count = round(94 * 154 * 0.15)
        selected = rng.choice(94 * 154, count, replace=False)
        palette = np.array(
            [[255, 0, 0], [0, 0, 255], [0, 180, 0]],
            dtype=np.uint8,
        )
        speckles = palette[rng.integers(0, len(palette), count)]
        pixels[
            y_coordinates.ravel()[selected] + 23,
            x_coordinates.ravel()[selected] + 23,
        ] = speckles
        image = Image.fromarray(pixels)
        ImageDraw.Draw(image).line((30, 55, 170, 80), fill="blue", width=3)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual([item.color for item in series], ["#0000ff"])
        self.assertTrue(series[0].is_continuous)

    def test_tracks_a_short_low_saturation_dashed_line_along_its_length(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        draw.line((30, 55, 170, 55), fill="red", width=2)
        for x in range(65, 116, 18):
            draw.line((x, 90, min(x + 14, 115), 90), fill="#eaf3ff", width=2)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 2)
        self.assertEqual(
            sorted(len(item.points) for item in series),
            [51, 141],
        )

    def test_detects_scatter_markers_as_individual_points(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        for x, y in ((50, 50), (100, 70), (150, 95)):
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="green")

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(len(series[0].points), 3)
        self.assertEqual(
            {(round(x), round(y)) for x, y in series[0].points},
            {(50, 50), (100, 70), (150, 95)},
        )

    def test_discards_tiny_candidates_when_a_continuous_series_exists(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        draw.line((30, 55, 170, 75), fill="blue", width=2)
        for x, y in ((60, 90), (130, 95)):
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="red")

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#0000ff")

    def test_keeps_two_scatter_points_when_no_continuous_series_exists(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        for x, y in ((60, 90), (130, 95)):
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="red")

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(len(series[0].points), 2)

    def test_separates_red_and_orange_lines(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        draw.line((30, 55, 170, 55), fill="red", width=2)
        draw.line((30, 90, 170, 90), fill="#ff8000", width=2)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 2)

    def test_detects_grayscale_lines_without_treating_axes_as_series(self):
        image = Image.new("L", (200, 140), 255)
        draw = ImageDraw.Draw(image)
        draw.line((20, 20, 20, 120), fill=0, width=2)
        draw.line((20, 120, 180, 120), fill=0, width=2)
        draw.line((30, 55, 170, 55), fill=85, width=2)
        draw.line((30, 90, 170, 90), fill=136, width=2)
        draw.line((30, 105, 170, 105), fill=245, width=2)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 3)
        self.assertEqual(
            {item.color for item in series},
            {"#555555", "#888888", "#f5f5f5"},
        )
        self.assertEqual(
            {item.points[0][1] for item in series},
            {55.5, 90.5, 105.5},
        )

    def test_ignores_repeated_grayscale_grid_lines(self):
        image = Image.new("L", (200, 140), 255)
        draw = ImageDraw.Draw(image)
        for y in (40, 60, 80, 100):
            draw.line((25, y, 175, y), fill=208, width=1)
        draw.line(
            [(30, 105), (70, 75), (110, 90), (170, 45)],
            fill=51,
            width=3,
        )

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#333333")

    def test_ignores_dashed_irregular_grayscale_grid_lines(self):
        image = Image.new("L", (200, 140), 255)
        draw = ImageDraw.Draw(image)
        for y in (40, 55, 78, 101):
            for x in range(25, 176, 20):
                draw.line((x, y, min(x + 11, 175), y), fill=208, width=1)
        draw.line(
            [(30, 105), (70, 75), (110, 90), (170, 45)],
            fill=51,
            width=3,
        )

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#333333")

    def test_ignores_grayscale_grid_lines_around_colored_data(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        for y in (40, 60, 80, 100):
            draw.line((25, y, 175, y), fill="#d0d0d0", width=1)
        draw.line(
            [(30, 105), (70, 75), (110, 90), (170, 45)],
            fill="red",
            width=3,
        )

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#ff0000")

    def test_ignores_antialiased_grid_lines(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        for y in (40, 60, 80, 100):
            draw.line((25, y, 175, y), fill="#d0d0d0", width=1)
        draw.line(
            [(30, 105), (70, 75), (110, 90), (170, 45)],
            fill="red",
            width=3,
        )
        image = image.resize((150, 105), Image.Resampling.LANCZOS).resize(
            (200, 140), Image.Resampling.LANCZOS
        )
        image = image.filter(ImageFilter.GaussianBlur(0.6))

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertTrue(series[0].color.startswith("#"))

    def test_tracks_the_tip_of_a_sharp_peak(self):
        image = Image.new("RGB", (200, 140), "white")
        ImageDraw.Draw(image).line(
            [(30, 100), (95, 99), (100, 25), (105, 99), (170, 100)],
            fill="red",
            width=3,
        )

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(min(y for _, y in series[0].points), 25)

    def test_detects_a_steep_spectral_trace(self):
        image = Image.new("RGB", (200, 140), "white")
        ImageDraw.Draw(image).line(
            [
                (30, 100),
                (34, 25),
                (40, 70),
                (48, 55),
                (55, 60),
                (62, 45),
                (75, 85),
                (90, 105),
                (170, 110),
            ],
            fill="#1f77b4",
            width=7,
        )

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual(len(series), 1)
        self.assertEqual(series[0].color, "#1f77b4")
        self.assertTrue(series[0].is_continuous)

    def test_ignores_short_grayscale_artifacts_next_to_a_trace(self):
        image = Image.new("RGB", (200, 140), "white")
        draw = ImageDraw.Draw(image)
        draw.line((30, 55, 170, 75), fill="blue", width=2)
        draw.line((100, 30, 140, 30), fill="#eeeeee", width=2)

        series = detect_color_series(image, self.calibration_points)

        self.assertEqual([item.color for item in series], ["#0000ff"])

    def test_reads_a_legend_name_from_a_matching_color_swatch(self):
        image = Image.new("RGB", (160, 50), "white")
        ImageDraw.Draw(image).line((40, 25, 55, 25), fill="red", width=3)
        ocr_words = {
            "text": ["Control"],
            "conf": ["90.5"],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
            "left": [65],
            "top": [18],
            "width": [50],
            "height": [15],
        }
        series = [DetectedSeries("#ff0000", 0, ((45, 25), (50, 25)))]

        with patch(
            "series_detection.pytesseract.image_to_data",
            return_value=ocr_words,
        ):
            names, available = read_legend_names(image, series)

        self.assertTrue(available)
        self.assertEqual(names, {0: "Control"})

    def test_reads_a_legend_name_from_a_matching_grayscale_swatch(self):
        image = Image.new("RGB", (160, 50), "white")
        ImageDraw.Draw(image).line((40, 25, 55, 25), fill="#555555", width=3)
        ocr_words = {
            "text": ["Control"],
            "conf": ["90.5"],
            "block_num": [1],
            "par_num": [1],
            "line_num": [1],
            "left": [65],
            "top": [18],
            "width": [50],
            "height": [15],
        }
        series = [DetectedSeries("#555555", None, ((45, 25), (50, 25)))]

        with patch(
            "series_detection.pytesseract.image_to_data",
            return_value=ocr_words,
        ):
            names, available = read_legend_names(image, series)

        self.assertTrue(available)
        self.assertEqual(names, {0: "Control"})

    def test_allows_manual_names_when_tesseract_is_not_installed(self):
        image = Image.new("RGB", (160, 50), "white")
        series = [DetectedSeries("#ff0000", 0, ((45, 25), (50, 25)))]

        with patch(
            "series_detection.pytesseract.image_to_data",
            side_effect=TesseractNotFoundError(),
        ):
            names, available = read_legend_names(image, series)

        self.assertFalse(available)
        self.assertEqual(names, {})
