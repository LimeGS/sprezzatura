from studio_api.services.field_progress import sample


def test_field_rate_needs_advancement_and_resets_by_attempt_phase_and_regression():
    key = ("rate-test", "attempt-a")
    assert sample(key, "catalog", 2, 10, 10.0, True) == (None, None, None)
    assert sample(key, "catalog", 4, 10, 20.0, True) == (0.2, 30.0, 20.0)
    assert sample(key, "catalog", 4, 10, 30.0, True) == (None, None, 20.0)
    assert sample(key, "catalog", 1, 10, 31.0, True) == (None, None, None)
    assert sample(key, "solve", 2, 10, 32.0, True) == (None, None, None)
    assert sample(("rate-test", "attempt-b"), "solve", 8, 10, 33.0, True) == (None, None, None)
    assert sample(key, "solve", 4, 10, 100.0, True) == (None, None, None)
    assert sample(key, "solve", None, 10, 101.0, True) == (None, None, None)
    assert sample(key, "solve", 5, 10, 102.0, False) == (None, None, None)
