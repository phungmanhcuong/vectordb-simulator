"""Persistence for a simulator: Simulator(path=...) keeps its state in a folder and finds it again after a restart.

The folder holds:

- ``snapshot.pickle``: one JSON header line (format, simulator, version, the number of the last request it holds),
  then the pickled state. It is written to a temporary file, flushed, renamed over the old one, and the folder is
  flushed too, so a crash leaves the old or the new snapshot, never half of one. The header is checked before anything
  is unpickled.
- ``journal.jsonl``: one line per request that may change the state (every method but GET): ``<crc32> <json>``. The
  JSON holds the request's number, the request (as it was before the simulator read it), whether it raised, and the
  values the simulator made up while answering it (new ids, the time), so that replaying it gives the very same state.
  A line is written and flushed to disk before the answer is returned; a write that fails is cut back off the file.
- ``lock``: held by the one process that uses the folder.

Opening a folder loads the snapshot and replays the journal lines that follow it, which must be numbered one after the
other and must behave as they did the first time. Only an unfinished last line is dropped (cut short by a crash: its
request never got an answer); a damaged line anywhere else stops the opening with an error and changes nothing. Every
``snapshot_every`` requests the state is written again and the journal starts over. ``sim.calls`` lists the calls of
the running process only.
"""
from __future__ import annotations

import base64
import binascii
import copy
import datetime
import errno
import json
import os
import pickle
import threading
import uuid
import zlib
from pathlib import Path

FORMAT = 2
PICKLE_PROTOCOL = 4                     # read by every Python the package supports
SKIP = ("_persist", "_lock", "_replaying", "_made", "_seq", "calls")


class CorruptState(RuntimeError):
    """The folder holds something the simulator cannot restore exactly."""


class Persistent:
    """Mixed into a simulator whose own handler is ``_handle(method, path, body)``."""

    _persist: "Store | None" = None
    _lock = None
    _replaying: list | None = None
    _made: list | None = None

    def _open_store(self, path, snapshot_every: int):
        store = Store(Path(path), snapshot_every)
        try:
            kind = f"{type(self).__module__}.{type(self).__qualname__}"
            found = store.load(kind, self.version)
            if found is None:                           # a new folder: the state as it starts, written at once
                self._seq = 0
                store.snapshot(kind, self.version, self._state(), 0)
            else:
                state, last, entries = found
                self.__dict__.update(state)
                self._seq = last
                for entry in entries:                   # replayed before the store is attached: nothing is written
                    self._replay(entry)
                store.trim(last)                        # only now: the journal changes once the state is known good
        except BaseException:
            store.release()
            raise
        self._lock = threading.RLock()
        self._persist = store

    def _replay(self, entry: dict):
        if entry["n"] != self._seq + 1:
            raise CorruptState(f"journal entry {entry['n']} follows entry {self._seq}: an entry is missing or repeated")
        self._replaying = list(entry.get("made") or [])
        failed = None
        try:
            self._handle(entry["m"], entry["p"], _decode(entry.get("b"), entry.get("bt")))
        except CorruptState:
            raise
        except Exception as e:  # noqa: BLE001
            failed = type(e).__name__
        finally:
            left, self._replaying = self._replaying, None
        if failed != entry.get("err"):
            raise CorruptState(f"journal entry {entry['n']} {'raised ' + failed if failed else 'did not raise'} on "
                               f"replay, unlike the first time ({entry.get('err') or 'no error'})")
        if left:
            raise CorruptState(f"journal entry {entry['n']} made fewer values on replay than the first time")
        self._seq = entry["n"]

    def _state(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in SKIP}

    def request(self, method: str, path: str, body=None) -> tuple:
        """Answer one HTTP request: (status, JSON body). With a path, a request that may change the state is written
        to the journal before its answer is returned."""
        if self._lock is None:
            return self._handle(method, path, body)
        with self._lock:
            store = self._persist
            if store is None:
                return self._handle(method, path, body)
            store.check()
            if method.upper() == "GET":
                return self._handle(method, path, body)
            kept, kind = _encode(body)                  # before the request runs: it may change the body
            self._made, failed, stopped = [], None, False
            try:
                return self._handle(method, path, body)
            except Exception as e:
                failed = type(e).__name__               # it changed what it changed: replay must do the same
                raise
            except BaseException as e:                  # interrupted halfway: memory and disk may differ now
                store.broken, stopped = e, True
                raise
            finally:
                made, self._made = self._made, None
                if not stopped:
                    entry = {"n": self._seq + 1, "m": method, "p": path, "b": kept, "made": made}
                    if kind:
                        entry["bt"] = kind
                    if failed:
                        entry["err"] = failed
                    try:
                        store.append(entry)
                    except BaseException as e:
                        store.broken = e                # the change is in memory, not on disk: stop here
                        raise
                    self._seq += 1
                    if store.due():
                        try:
                            store.snapshot(store.kind, self.version, self._state(), self._seq)
                        except Exception:  # noqa: BLE001   (the journal still holds everything; tried again later)
                            store.count = 0

    def start(self, host: str = "127.0.0.1", port: int = 0, api_key=None, read_only_api_key=None):
        """Serve this simulator over HTTP on its own thread; returns the server (``.url``, ``.stop()``)."""
        from .server import Server
        return Server(self, host, port, api_key=api_key, read_only_api_key=read_only_api_key).start()

    def snapshot(self):
        """Write the whole state now (the journal starts over)."""
        if self._lock is None:
            return
        with self._lock:
            if self._persist is not None:
                self._persist.check()
                self._persist.snapshot(self._persist.kind, self.version, self._state(), self._seq)

    def close(self):
        """Write the state, stop writing and free the folder (the simulator still answers, in memory)."""
        if self._lock is None:
            return
        with self._lock:
            store = self._persist
            if store is None:
                return
            try:
                if store.broken is None and os.getpid() == store.pid:
                    store.snapshot(store.kind, self.version, self._state(), self._seq)
            finally:
                store.release()
                self._persist = None

    # -- values the simulator makes up: recorded on the way, given back on replay

    def _fresh(self, kind: str):
        if self._replaying is not None:
            if not self._replaying:
                raise CorruptState("replay asked for more made-up values than the first run made")
            value = self._replaying.pop(0)
        else:
            value = str(uuid.uuid4()) if kind == "uuid" else datetime.datetime.now(datetime.timezone.utc).isoformat()
            if self._made is not None:
                self._made.append(value)
        return datetime.datetime.fromisoformat(value) if kind == "now" else value


class Store:
    def __init__(self, folder: Path, every: int):
        self.folder, self.every, self.count = folder, max(1, int(every)), 0
        self.kind, self.broken, self.pid, self.torn = "", None, os.getpid(), False
        new = not folder.exists()
        folder.mkdir(parents=True, exist_ok=True)
        if new:
            _sync_dir(folder.parent)
        self.snap, self.log = folder / "snapshot.pickle", folder / "journal.jsonl"
        self.fd = None
        self.lock = open(folder / "lock", "a+b")       # one process per folder: a second one would fork the state
        try:
            _lock(self.lock, folder)
        except BaseException:
            self.lock.close()
            raise

    def check(self):
        if self.broken is not None:
            raise RuntimeError(f"the state in {self.folder} could not be written ({self.broken!r}); "
                               "open the folder again")
        if os.getpid() != self.pid:
            raise RuntimeError(f"{self.folder} belongs to process {self.pid}: open it again in this process")

    def release(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if not self.lock.closed:
            self.lock.close()                         # closing the file drops the lock

    def load(self, kind: str, version: str):
        self.kind = kind
        if not self.snap.exists():
            if self.log.exists() and self.log.stat().st_size > 0:
                raise CorruptState(f"{self.log} has requests but {self.snap} is missing")
            return None
        with open(self.snap, "rb") as f:
            try:
                head = json.loads(f.readline())
            except ValueError:
                raise CorruptState(f"{self.snap} has no readable header") from None
            if not isinstance(head, dict) or head.get("format") != FORMAT:
                raise CorruptState(f"{self.snap} is not in format {FORMAT}")
            if head.get("kind") != kind:
                raise ValueError(f"{self.folder} holds a {head.get('kind')} state, not a {kind}")
            if head.get("version") != version:
                raise ValueError(f"{self.folder} holds a {head.get('version')} state, not {version}")
            state = pickle.load(f)
        last = head["last"]
        return state, last, [e for e in self._read() if e["n"] > last]

    def _read(self) -> list:
        if not self.log.exists():
            self.torn = False
            return []
        lines = self.log.read_bytes().split(b"\n")
        tail = lines.pop()                             # after the last newline: a write cut short, or nothing
        entries = []
        for i, raw in enumerate(lines):
            entry = _unframe(raw)
            if entry is None:
                raise CorruptState(f"{self.log} line {i + 1} is damaged (lines follow it: not a write cut short)")
            entries.append(entry)
        self.torn = bool(tail)
        return entries

    def trim(self, last: int):
        """After a good replay: the journal without an unfinished end and without the lines the snapshot holds."""
        entries = self._read()
        if self.torn or any(e["n"] <= last for e in entries):
            self._rewrite([e for e in entries if e["n"] > last])
        else:
            self.count = len(entries)

    def _rewrite(self, entries):
        tmp = self.log.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for e in entries:
                f.write(_frame(e))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.log)
        _sync_dir(self.folder)
        self.count, self.torn = len(entries), False

    def append(self, entry: dict):
        line = _frame(entry)
        if self.fd is None:
            self.fd = os.open(self.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        start = os.fstat(self.fd).st_size
        try:
            view = memoryview(line)
            while view:
                view = view[os.write(self.fd, view):]
            os.fsync(self.fd)
        except BaseException:
            try:                                       # a part of the line must not stay in the file
                os.ftruncate(self.fd, start)
                os.fsync(self.fd)
            except OSError:
                pass
            raise
        self.count += 1

    def due(self) -> bool:
        return self.count >= self.every

    def snapshot(self, kind: str, version: str, state: dict, last: int):
        self.kind = kind
        head = json.dumps({"format": FORMAT, "kind": kind, "version": version, "last": last}).encode() + b"\n"
        tmp = self.snap.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(head)
            pickle.dump(state, f, protocol=PICKLE_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.snap)                   # the journal lines up to `last` are now in the snapshot
        _sync_dir(self.folder)                       # raises if the rename is not durable: the journal stays
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self._rewrite([])


def _frame(entry: dict) -> bytes:
    text = json.dumps(entry, separators=(",", ":"), ensure_ascii=False).encode()
    return f"{zlib.crc32(text):08x} ".encode() + text + b"\n"


def _unframe(raw: bytes):
    if len(raw) < 10 or raw[8:9] != b" ":
        return None
    text = raw[9:]
    try:
        if int(raw[:8], 16) != zlib.crc32(text):
            return None
        entry = json.loads(text)
    except ValueError:
        return None
    if not isinstance(entry, dict) or not isinstance(entry.get("n"), int) or "m" not in entry or "p" not in entry:
        return None
    return entry


def _encode(body):
    """(the body as JSON can hold it, its kind when it is not plain JSON). Raises before the request runs when the
    body cannot be kept."""
    if isinstance(body, (bytes, bytearray)):
        return base64.b64encode(bytes(body)).decode(), type(body).__name__
    kept = copy.deepcopy(body)
    if json.loads(json.dumps(kept)) != kept:           # tuples, integer keys: they would come back changed
        raise TypeError("the body must be JSON (dicts with text keys, lists, text, numbers, true/false/null)")
    return kept, None


def _decode(body, kind):
    if kind in ("bytes", "bytearray"):
        try:
            raw = base64.b64decode(body, validate=True)
        except (binascii.Error, TypeError):
            raise CorruptState("a journal body cannot be read back") from None
        return bytearray(raw) if kind == "bytearray" else raw
    return body


def _sync_dir(folder: Path):
    """A rename is durable once the folder itself is flushed (POSIX); Windows has no such call."""
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    except OSError as e:
        if e.errno != errno.EINVAL:                    # EINVAL: this file system cannot flush folders
            raise
    finally:
        os.close(fd)


def _lock(handle, folder: Path):
    try:
        import fcntl
    except ImportError:                                # Windows
        import msvcrt
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError(f"{folder} is in use by another simulator") from None
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            raise RuntimeError(f"{folder} is in use by another simulator") from None
        raise
