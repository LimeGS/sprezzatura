"""Read-only convergence checks must match the solver's multiplication order."""

import math

from winding_field.field_convergence import _residual_passed


def test_verification_near_the_rounding_boundary():
    rhs = 7.7943055764260825
    tolerance = 1e-6
    residual = tolerance * rhs
    assert residual / rhs > tolerance
    receipt = dict(
        rtol=tolerance,
        rhs_l2=rhs,
        residual_l2=residual,
        relative_residual=residual / rhs,
        fixed_storage_max_error=0,
    )
    assert _residual_passed(receipt, tolerance)
    larger = math.nextafter(residual, math.inf)
    assert not _residual_passed(
        dict(receipt, residual_l2=larger, relative_residual=larger / rhs), tolerance
    )
    for key in receipt:
        for value in (True, None, -1, math.inf, math.nan):
            assert not _residual_passed({**receipt, key: value}, tolerance)


def test_verification_of_zero_right_hand_side():
    receipt = dict(
        rtol=1e-6,
        rhs_l2=0.0,
        residual_l2=0.0,
        relative_residual=0.0,
        fixed_storage_max_error=0,
    )
    assert _residual_passed(receipt, 1e-6)
    assert _residual_passed(dict(receipt, rhs_l2=1e-12), 1e-6)
    for key in ("rtol", "residual_l2", "fixed_storage_max_error", "relative_residual"):
        assert not _residual_passed({**receipt, key: 1e-12}, 1e-6)
