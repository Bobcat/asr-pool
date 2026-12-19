from __future__ import annotations

import fcntl
import logging
import os
import re
import shutil
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


class PoolWorkspaces:
    """One local pool owns the spool. Request IDs never name files."""

    def __init__(self, work_root: Path) -> None:
        self.root = work_root / ".asr-jobs-v1"
        self._fd: int | None = None
        self.busy: set[Path] = set()
        self._retry: set[Path] = set()
        self._downloads: Counter[Path] = Counter()

    def start(self) -> None:
        self.root.mkdir(mode=0o700, exist_ok=True)
        fd = os.open(self.root, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise PermissionError("ASR spool must be private to the pool user")
            self._fd = fd
            for path in self.root.iterdir():
                if re.fullmatch(r"[0-9a-f]{32}", path.name) and not path.is_symlink() and path.is_dir():
                    self.remove(path)
        except BaseException:
            self._fd = None
            os.close(fd)
            raise

    def close(self) -> None:
        if self._fd is not None:
            self.retry()
            os.close(self._fd)
            self._fd = None

    def create(self, *, filename: str, data: bytes) -> Path:
        if self._fd is None or Path(filename).name != filename or not filename.startswith("input."):
            raise ValueError("Invalid ASR upload destination")
        job = self.root / uuid4().hex
        job.mkdir(mode=0o700)
        try:
            src = job / "audio" / filename
            src.parent.mkdir(mode=0o700)
            src.write_bytes(data)
            return src
        except BaseException:
            self.remove(job)
            raise

    @contextmanager
    def downloading(self, job: Path):
        self._downloads[job] += 1
        try:
            yield
        finally:
            self._downloads[job] -= 1
            if not self._downloads[job]:
                del self._downloads[job]
                if job in self._retry:
                    self.remove(job)

    def remove(self, path: Path) -> None:
        job = path.parent if path.name == "audio" else path
        if self._fd is None or job.parent != self.root or not re.fullmatch(r"[0-9a-f]{32}", job.name):
            raise ValueError("Invalid ASR cleanup destination")
        if job in self.busy or self._downloads[job]:
            self._retry.add(path)
            return
        try:
            if self.root.is_symlink() or job.is_symlink():
                raise OSError("ASR workspace replaced by symbolic link")
            shutil.rmtree(path)
        except FileNotFoundError:
            pass
        except OSError as exc:
            self._retry.add(path)
            logging.warning("ASR workspace cleanup deferred (%s)", type(exc).__name__)
            return
        self._retry.discard(path)

    def retry(self) -> None:
        for path in tuple(self._retry):
            self.remove(path)
