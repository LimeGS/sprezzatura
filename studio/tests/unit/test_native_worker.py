"""Use the same Linux directory lease as the native queue."""

import fcntl
import os

from studio_api.routers.admin import native_worker_status


def test_native_worker_status_tracks_exclusive_lease(tmp_path):
    assert native_worker_status(tmp_path) == "OFFLINE"
    fd = os.open(tmp_path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert native_worker_status(tmp_path) == "ONLINE"
        (tmp_path / "STOP").touch()
        assert native_worker_status(tmp_path) == "DRAINING"
    finally:
        os.close(fd)
    assert native_worker_status(tmp_path) == "OFFLINE"


def test_missing_queue_does_not_imply_online(tmp_path):
    assert native_worker_status(tmp_path / "pending") == "OFFLINE"
