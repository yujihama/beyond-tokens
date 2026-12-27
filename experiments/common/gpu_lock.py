"""Cross-process exclusive GPU file lock using experiments/.gpu.lock."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK_PATH = REPO_ROOT / "experiments" / ".gpu.lock"


class GpuLockTimeoutError(TimeoutError):
    """Raised when the exclusive GPU lock cannot be acquired before timeout."""


def _acquire_os_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release_os_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


class GpuLock:
    """Exclusive cross-process lock backed by a sentinel lock file.

    Usage:
        with GpuLock(label="g0_qwen15b"):
            ...
    """

    def __init__(
        self,
        lock_path: str | Path | None = None,
        label: str = "",
        timeout_seconds: float | None = 3600.0,
        poll_interval_seconds: float = 0.25,
    ) -> None:
        env_path = os.environ.get("GPU_LOCK_PATH")
        self.lock_path = Path(lock_path or env_path or DEFAULT_LOCK_PATH)
        self.info_path = self.lock_path.with_name(self.lock_path.name + ".info")
        self.label = label
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = max(0.05, float(poll_interval_seconds))
        self._fd: int | None = None
        self.acquired_at: str | None = None

    def acquire(self) -> "GpuLock":
        if self._fd is not None:
            raise RuntimeError("GpuLock instance is already held.")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT
        fd = os.open(str(self.lock_path), flags, 0o666)
        try:
            # Ensure at least 1 byte exists for Windows msvcrt byte-range locking.
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\n")
            start = time.monotonic()
            while True:
                try:
                    _acquire_os_lock(fd)
                    break
                except OSError:
                    if (
                        self.timeout_seconds is not None
                        and (time.monotonic() - start) >= self.timeout_seconds
                    ):
                        holder = self.read_holder_info()
                        raise GpuLockTimeoutError(
                            f"Timed out waiting for GPU lock {self.lock_path} "
                            f"after {self.timeout_seconds:.1f}s (holder={holder})."
                        )
                    time.sleep(self.poll_interval_seconds)
            self._fd = fd
            self.acquired_at = datetime.now(timezone.utc).isoformat()
            info = {
                "pid": os.getpid(),
                "label": self.label,
                "acquired_at": self.acquired_at,
                "lock_path": str(self.lock_path),
            }
            try:
                self.info_path.write_text(
                    json.dumps(info, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            except OSError:
                pass
            return self
        except Exception:
            if self._fd is None:
                os.close(fd)
            raise

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            try:
                if self.info_path.exists():
                    self.info_path.unlink()
            except OSError:
                pass
            _release_os_lock(fd)
        finally:
            os.close(fd)

    def read_holder_info(self) -> dict | None:
        try:
            return json.loads(self.info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def __enter__(self) -> "GpuLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


@contextmanager
def gpu_lock(
    label: str = "",
    lock_path: str | Path | None = None,
    timeout_seconds: float | None = 3600.0,
    poll_interval_seconds: float = 0.25,
) -> Iterator[GpuLock]:
    """Context manager acquiring the shared exclusive GPU lock."""
    lock = GpuLock(
        lock_path=lock_path,
        label=label,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
    )
    with lock:
        yield lock
