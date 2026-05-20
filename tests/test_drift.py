"""Tests for drift detection logic."""

import numpy as np
import pytest
from src.data.drift import compute_psi, DriftDetector


class TestComputePSI:
    def test_identical_distributions_zero_psi(self):
        data = np.random.normal(0, 1, 10_000)
        psi = compute_psi(data, data.copy())
        assert psi < 0.01

    def test_shifted_distribution_high_psi(self):
        expected = np.random.normal(0, 1, 10_000)
        actual = np.random.normal(5, 1, 10_000)   # large shift
        psi = compute_psi(expected, actual)
        assert psi > 0.2

    def test_returns_float(self):
        data = np.random.normal(0, 1, 1000)
        result = compute_psi(data, data)
        assert isinstance(result, float)

    def test_handles_nan(self):
        data = np.array([1.0, 2.0, np.nan, 3.0, 4.0] * 200)
        psi = compute_psi(data, data)
        assert not np.isnan(psi)
