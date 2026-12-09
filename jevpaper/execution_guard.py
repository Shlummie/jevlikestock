"""An OS-backed lease shared by experiment runners using the same data directory."""
from pathlib import Path
import os
import threading


class ExperimentLease:
    def __init__(self, data_folder):
        self.path = Path(data_folder) / ".experiment-active.lock"
        self.file = None
        self.lock = threading.RLock()

    @property
    def held(self):
        return self.file is not None

    def acquire(self):
        with self.lock:
            if self.held:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            f = self.path.open("a+b")
            try:
                f.seek(0)
                if not f.read(1):
                    f.write(b"0"); f.flush()
                f.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                raise ValueError("Another experiment is active. Stop and save it before starting this run.") from None
            self.file = f

    def release(self):
        with self.lock:
            if self.file is None:
                return
            f, self.file = self.file, None
            try:
                f.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_UN)
            finally:
                f.close()
