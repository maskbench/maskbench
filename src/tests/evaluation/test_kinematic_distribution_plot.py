"""Regression coverage for distribution limit estimation and binning."""
import unittest

import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma

from evaluation.metrics.metric_result import (
    COORDINATE_AXIS, FRAME_AXIS, KEYPOINT_AXIS, PERSON_AXIS, MetricResult,
)
from evaluation.plots.kinematic_distribution_plot import KinematicDistributionPlot


def metric_result(vectors, mask=False):
    data = np.asarray(vectors, dtype=float).reshape(-1, 1, 1, 2)
    return MetricResult(
        ma.array(data, mask=mask),
        [FRAME_AXIS, PERSON_AXIS, KEYPOINT_AXIS, COORDINATE_AXIS],
        'Velocity', 'video', unit='pixels/frame',
    )


class TestKinematicDistributionPlot(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_histogram_uses_one_magnitude_per_vector(self):
        plot = KinematicDistributionPlot('Velocity', kinematic_limit=10)
        figure, _ = plot.draw({'Velocity': {'model': {'video': metric_result([(3, 4)])}}})
        expected = np.zeros(11)
        expected[5] = 100
        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), expected)
        self.assertGreaterEqual(figure.axes[0].get_ylim()[1], 100)

    def test_missing_videos_and_models_do_not_change_limit(self):
        valid = {'valid': metric_result([(3, 4), (6, 8)])}
        mixed = dict(valid, masked=metric_result([(90, 90)], mask=True),
                     nan=metric_result([(float('nan'), 1)]),
                     inf=metric_result([(float('inf'), 1)]))
        for models in ({'missing': {}, 'model': mixed}, {'model': mixed, 'missing': {}}):
            with self.subTest(order=list(models)):
                plot = KinematicDistributionPlot('Velocity')
                figure, _ = plot.draw({'Velocity': models})
                self.assertEqual(plot.kinematic_limit, 10)
                self.assertEqual(len(figure.axes[0].lines), 1)
                self.assertEqual(plot.unit, 'pixels/frame')
                self.assertEqual(np.sum(figure.axes[0].lines[0].get_ydata()), 100)

    def test_all_invalid_and_empty_results_render(self):
        for models in ({}, {'empty': {}}, {'masked': {'video': metric_result([(3, 4)], mask=True)}}):
            with self.subTest(models=list(models)):
                plot = KinematicDistributionPlot('Velocity')
                with self.assertLogs(level='WARNING'):
                    figure, _ = plot.draw({'Velocity': models})
                self.assertTrue(np.isfinite(plot.kinematic_limit))
                self.assertGreater(plot.kinematic_limit, 0)
                self.assertTrue(np.all(np.diff(plot._create_bin_edges_and_labels()[0]) > 0))
                self.assertEqual(len(figure.axes[0].lines), 0)

    def test_zero_motion_and_overflow_bin(self):
        plot = KinematicDistributionPlot('Velocity')
        figure, _ = plot.draw({'Velocity': {'model': {'video': metric_result([(0, 0)])}}})
        self.assertGreater(plot.kinematic_limit, 0)
        expected = np.zeros(11)
        expected[0] = 100
        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), expected)
        plot = KinematicDistributionPlot('Velocity', kinematic_limit=10)
        figure, _ = plot.draw({'Velocity': {'model': {'video': metric_result([(0, 0), (-30, 40)])}}})
        expected[[0, 10]] = 50
        np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), expected)

    def test_empty_distribution_is_finite(self):
        plot = KinematicDistributionPlot('Velocity', kinematic_limit=10)
        edges, _ = plot._create_bin_edges_and_labels()
        np.testing.assert_array_equal(plot._compute_distribution(np.array([]), edges), np.zeros(11))

    def test_fractional_explicit_limit_produces_distinct_bins(self):
        plot = KinematicDistributionPlot('Velocity', kinematic_limit=0.5)
        edges, _ = plot._create_bin_edges_and_labels()
        self.assertTrue(np.all(np.diff(edges) > 0))
        plot = KinematicDistributionPlot('Velocity', kinematic_limit=0.5)
        figure, _ = plot.draw({'Velocity': {'model': {'video': metric_result([(0.03, 0.04)])}}})
        self.assertEqual(np.sum(figure.axes[0].lines[0].get_ydata()), 100)

    def test_coordinate_axis_shapes_and_native_partial_masks(self):
        # Preserve MetricResult's native masked reduction semantics: a vector
        # with an available finite coordinate can have a finite magnitude.
        vectors = ma.array([[3., 4.], [np.nan, 6.], [7., np.inf], [4., 8.]],
                           mask=[[False, False], [False, False], [False, False], [True, False]])
        for source, axes, bins in (
            (vectors, [FRAME_AXIS, COORDINATE_AXIS], [5, 6, 7, 8]),
            (vectors.T, [COORDINATE_AXIS, FRAME_AXIS], [5, 6, 7, 8]),
            (ma.array([[0., 3., 4.], [0., np.inf, 5.]]), [FRAME_AXIS, COORDINATE_AXIS], [5, 5]),
            (ma.array([3., 4.]), [COORDINATE_AXIS], [5]),
        ):
            with self.subTest(shape=source.shape, axes=axes):
                plot = KinematicDistributionPlot('Velocity', kinematic_limit=10)
                result = MetricResult(source, axes, 'Velocity', 'video')
                figure, _ = plot.draw({'Velocity': {'model': {'video': result}}})
                expected = np.bincount(bins, minlength=11) * 100 / len(bins)
                np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), expected)

    def test_exact_decimal_limit_is_overflow_edge(self):
        for limit in (0.3, 3.7, 10.1, 1e100):
            with self.subTest(limit=limit):
                plot = KinematicDistributionPlot('Velocity', kinematic_limit=limit)
                edges, _ = plot._create_bin_edges_and_labels()
                self.assertEqual(edges[-2], limit)
                self.assertTrue(np.isinf(edges[-1]))
                near = np.nextafter(limit, 0)
                values = plot._flatten_clip_validate(np.array([near, limit, np.nextafter(limit, np.inf)]))
                distribution = plot._compute_distribution(values, edges)
                np.testing.assert_allclose(distribution[-2:], [100 / 3, 200 / 3])

    def test_invalid_explicit_limits_fail_clearly(self):
        for limit in (0, -1, np.inf, np.nan):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'finite and positive'):
                KinematicDistributionPlot('Velocity', kinematic_limit=limit)
        tiny = KinematicDistributionPlot('Velocity', kinematic_limit=np.nextafter(0., 1.))
        with self.assertRaisesRegex(ValueError, 'distinct bin edges'):
            tiny._create_bin_edges_and_labels()

    def test_already_aggregated_scalar_without_coordinate_axis_is_rejected(self):
        result = MetricResult(np.array([2., 3.]), [FRAME_AXIS], 'Velocity', 'video')
        with self.assertRaisesRegex(ValueError, 'coordinate axis'):
            KinematicDistributionPlot('Velocity').draw({'Velocity': {'model': {'video': result}}})

    def test_randomized_magnitude_histogram_oracle(self):
        rng = np.random.default_rng(20261225)
        for dimensions in (2, 3):
            for limit in (0.3, 7.1, 10.0, 50.0):
                with self.subTest(dimensions=dimensions, limit=limit):
                    vectors = rng.normal(size=(40, dimensions)) * 8
                    mask = rng.random(vectors.shape) < 0.25
                    vector_array = ma.array(vectors, mask=mask)
                    vectors[0, :] = np.nan
                    vectors[1, :] = np.inf
                    mask[2, :] = True
                    result = MetricResult(vector_array, [FRAME_AXIS, COORDINATE_AXIS], 'Velocity', 'video')
                    plot = KinematicDistributionPlot('Velocity', kinematic_limit=limit)
                    figure, _ = plot.draw({'Velocity': {'model': {'video': result}}})
                    # Independent scalar norm and interval membership.
                    expected = np.zeros(11)
                    count = 0
                    for row, row_mask in zip(vectors, mask):
                        valid = [float(v) for v, m in zip(row, row_mask) if not m and np.isfinite(v)]
                        if not valid:
                            continue
                        norm = sum(v * v for v in valid) ** 0.5
                        index = min(int(norm / limit * 10), 10)
                        expected[index] += 1
                        count += 1
                    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), expected * 100 / count)
                    plt.close(figure)
