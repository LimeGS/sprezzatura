from studio_worker.launcher import safe_env


def test_runtime_progress_environment_survives_restricted_launcher():
    env = safe_env(
        {
            "STUDIO_PROGRESS_PATH": "/workspace/progress/attempt.json",
            "STUDIO_ATTEMPT_ID": "attempt",
            "STUDIO_OPERATION_ID": "wf.run",
            "UNSAFE_OTHER": "ignored",
        }
    )
    assert env["STUDIO_ATTEMPT_ID"] == "attempt"
    assert env["STUDIO_PROGRESS_PATH"] == "/workspace/progress/attempt.json"
    assert env["STUDIO_OPERATION_ID"] == "wf.run"
    assert "UNSAFE_OTHER" not in env
