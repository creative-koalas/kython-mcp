"""
Process-based Python interpreter runner.
Each session spawns its own Python process, enabling custom Python executables.
"""

import asyncio
import codecs
import fcntl
import json
import os
import select
import signal
import socket
import subprocess
import termios
import threading
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .redaction import SecretRedactor

# A detached child may keep a pipe open after the worker exits.
_READER_POLL_MS = 200


class BusyError(RuntimeError):
    """Raised when the interpreter is busy executing code."""


class AsyncInterpreterRunner:
    def __init__(
        self,
        name: str = "default",
        loop: Optional[asyncio.AbstractEventLoop] = None,
        python_executable: Optional[str] = None,
        worker_path: Optional[str] = None,
        execution_env: dict[str, str] | None = None,
        output_secrets: tuple[str, ...] = (),
        isolated_process_group: bool = False,
    ):
        self.name = name
        self._loop = loop or asyncio.get_event_loop()
        self.python_executable = python_executable
        self.worker_path = worker_path
        self._execution_env = execution_env
        self._output_secrets = output_secrets
        self._isolated_process_group = isolated_process_group
        self._process_group_closed = False
        self._redactors = {
            key: SecretRedactor(output_secrets) for key in ("stdout", "stderr", "result")
        }

        self._control_lock = threading.Lock()
        self._stop = False

        self._running = False
        self._cell_id = 0
        self._cell_done = asyncio.Event()
        self._last_exc: Optional[str] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._current_buf: Dict[str, List[str]] = {
            "stdout": [],
            "stderr": [],
            "result": [],
        }
        self._results: Dict[int, Dict[str, object]] = {}
        self._active_cid: Optional[int] = None
        self._cell_sources: Dict[int, str] = {}
        self._active_source: Optional[str] = None

        # 事件流 (支持多订阅者的广播)
        self._event_subscribers: List[asyncio.Queue] = []

        self._start_process()

    @dataclass(frozen=True)
    class OutputSnapshot:
        stdout: str
        stderr: str
        result: str

    def _start_process(self) -> None:
        python_executable = self.python_executable or "python"
        worker_path = (
            Path(self.worker_path)
            if self.worker_path
            else Path(__file__).with_name("worker.py")
        )

        self._control, child = socket.socketpair()
        try:
            with child:
                self._proc = subprocess.Popen(
                    [python_executable, "-u", str(worker_path), str(child.fileno())],
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env={**os.environ, **self._execution_env} if self._execution_env is not None else None,
                    start_new_session=self._isolated_process_group,
                )
        except BaseException:
            self._control.close()
            raise
        finally:
            # Only the worker owns the injected environment after startup.
            self._execution_env = None

        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()

    def _reader_loop(self) -> None:
        """Order worker frames and raw output on one reader, without waiting for pipe EOF."""
        decoder = codecs.getincrementaldecoder("utf-8")
        outputs: dict[int, tuple[str, codecs.IncrementalDecoder]] = {}
        # The two pipe descriptors can arrive before the complete start frame.
        pipes: list[int] = []
        control_fd = self._control.fileno()
        poll = select.poll()
        poll.register(control_fd, select.POLLIN)

        def read_output(fd: int, *, final: bool = False) -> None:
            kind, stream_decoder = outputs[fd]
            if final:
                # A detached child can keep writing. Drain only the bytes already
                # queued at cell_end, including a final line without a newline.
                queued = array("i", [0])
                fcntl.ioctl(fd, termios.FIONREAD, queued)
                data = os.read(fd, queued[0]) if queued[0] else b""
            else:
                data = os.read(fd, 65536)
            if final or not data:
                poll.unregister(fd)
                del outputs[fd]
            text = stream_decoder.decode(data, final=final or not data)
            if text:
                self._publish({"type": kind, "chunk": text})

        pending = bytearray()
        try:
            while not self._stop:
                ready = {fd for fd, _ in poll.poll(_READER_POLL_MS)}
                if control_fd in ready:
                    ready.remove(control_fd)
                    chunk, fds, _, _ = socket.recv_fds(self._control, 65536, 2)
                    pipes.extend(fds)
                    for fd in fds:
                        os.set_inheritable(fd, False)
                    if not chunk:
                        break
                    pending.extend(chunk)
                    if b"\n" not in chunk:
                        continue
                    frames = pending.split(b"\n")
                    pending = frames.pop()
                    for frame in frames:
                        msg = json.loads(frame)
                        if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
                            return
                        if msg["type"] == "cell_start":
                            if len(pipes) != 2 or outputs:
                                return
                            for fd, kind in zip(pipes, ("stdout", "stderr"), strict=True):
                                outputs[fd] = (kind, decoder(errors="replace"))
                                poll.register(fd, select.POLLIN)
                        elif msg["type"] == "cell_end":
                            for fd in tuple(outputs):
                                read_output(fd, final=True)
                            while pipes:
                                os.close(pipes.pop())
                            # The drain consumed any pipe readiness from this poll.
                            ready.clear()
                        self._publish(msg)
                for fd in ready:
                    read_output(fd)
        except (OSError, ValueError):
            # A broken control channel cannot supply a trustworthy result.
            return
        finally:
            for fd in pipes:
                os.close(fd)
            if not self._stop:
                self._control.close()
                self._loop.call_soon_threadsafe(self._worker_exited)

    def _publish(self, msg: dict) -> None:
        msg["session"] = self.name
        self._loop.call_soon_threadsafe(self._handle_msg, msg)

    def _worker_exited(self) -> None:
        # EOF without cell_end supplies no evidence of the execution outcome.
        # Wake waiters so the receipt owner can report unknown instead of waiting forever.
        self._running = False
        self._cell_done.set()

    def _send_control(self, payload: dict) -> None:
        frame = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        with self._control_lock:
            self._control.sendall(frame)

    def _request_reader_stop(self) -> None:
        self._stop = True
        if self._proc.poll() is not None:
            return
        try:
            self._send_control({"type": "close"})
        except OSError:
            return  # The worker already closed its end.

    def get_active_source(self) -> Optional[str]:
        return self._active_source

    def get_cell_source(self, cid: int) -> Optional[str]:
        return self._cell_sources.get(cid)

    def _handle_msg(self, msg: dict) -> None:
        """Apply one message on the event loop before processing the next one."""
        msg_type = msg.get("type")
        if msg_type == "cell_start":
            self._active_cid = msg["cell_id"]
        elif msg_type in self._redactors:
            if self._active_cid is None:
                return
            field = "repr" if msg_type == "result" else "chunk"
            text = self._redactors[msg_type].feed(msg[field])
            self._current_buf[msg_type].append(text)
            msg[field] = text
        elif msg_type == "cell_end":
            cid = msg["cell_id"]
            if cid != self._active_cid:
                return
            for output_type, redactor in self._redactors.items():
                tail = redactor.feed("", final=True)
                if tail:
                    self._current_buf[output_type].append(tail)
            if msg.get("exception") is not None:
                msg["exception"] = SecretRedactor(self._output_secrets).feed(
                    msg["exception"], final=True
                )
            self._last_exc = msg.get("exception")
            out = self.get_current_output()
            duration_seconds = None
            if msg.get("timing_ms") is not None:
                duration_seconds = float(msg.get("timing_ms")) / 1000.0
            self._results[cid] = {
                "cell_id": cid,
                "stdout": out.stdout,
                "stderr": out.stderr,
                "result": out.result,
                "exception": self._last_exc,
                "duration_seconds": duration_seconds,
            }
            self._cell_done.set()
            self._running = False
            self._worker_thread = None
            self._active_cid = None
            self._active_source = None

        for subscriber in self._event_subscribers:
            try:
                subscriber.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    # ---------- Public API ----------
    @property
    def is_running(self) -> bool:
        return self._running

    def get_current_output(self) -> "AsyncInterpreterRunner.OutputSnapshot":
        return AsyncInterpreterRunner.OutputSnapshot(
            stdout="".join(self._current_buf["stdout"]),
            stderr="".join(self._current_buf["stderr"]),
            result="".join(self._current_buf["result"]),
        )

    def start_cell(self, source: str, *, execution_context: str | None = None) -> int:
        if self._running:
            raise BusyError(f"Session {self.name} is already running cell {self._cell_id}")

        # A zero-wait snapshot can be read before the worker sends cell_start.
        self._current_buf = {"stdout": [], "stderr": [], "result": []}
        self._last_exc = None
        self._running = True
        self._cell_done = asyncio.Event()
        self._cell_id += 1
        cid = self._cell_id

        self._cell_sources[cid] = source
        self._active_source = source

        self._send_control({
            "type": "run_cell", "cell_id": cid, "source": source,
            "execution_context": execution_context,
        })
        return cid

    async def wait_cell(self, cid: int, timeout: Optional[float] = None) -> Dict[str, object]:
        if cid in self._results:
            return self._results[cid]
        if cid != self._active_cid:
            await asyncio.wait_for(self._cell_done.wait(), timeout=timeout)
            if cid in self._results:
                return self._results[cid]
            raise ValueError("Cell ID not found or not the active cell")
        await asyncio.wait_for(self._cell_done.wait(), timeout=timeout)
        return self._results.get(
            cid,
            {
                "cell_id": cid,
                "stdout": "",
                "stderr": "",
                "result": "",
                "exception": "Result unavailable",
            },
        )

    def get_cell_snapshot(self, cid: Optional[int] = None) -> Dict[str, object]:
        if cid is not None and cid in self._results:
            r = self._results[cid]
            return {
                "cell_id": r["cell_id"],
                "stdout": r["stdout"],
                "stderr": r["stderr"],
                "result": r["result"],
                "exception": r.get("exception"),
                "running": False,
                "done": True,
                "source": self._cell_sources.get(cid),
            }

        target_cid = cid
        if target_cid is None:
            if self._active_cid is not None:
                target_cid = self._active_cid
            elif self._results:
                target_cid = max(self._results)
            else:
                raise ValueError("No cells available")

        if target_cid == self._active_cid:
            out = self.get_current_output()
            return {
                "cell_id": target_cid,
                "stdout": out.stdout,
                "stderr": out.stderr,
                "result": out.result,
                "exception": None,
                "running": True,
                "done": False,
                "source": self._active_source,
            }

        if target_cid in self._results:
            r = self._results[target_cid]
            return {
                "cell_id": r["cell_id"],
                "stdout": r["stdout"],
                "stderr": r["stderr"],
                "result": r["result"],
                "exception": r.get("exception"),
                "running": False,
                "done": True,
                "source": self._cell_sources.get(target_cid),
            }

        raise ValueError("Cell ID not found")

    def list_cells(self) -> List[Dict[str, object]]:
        cells = []
        for cid in sorted(self._results.keys()):
            r = self._results[cid]
            cells.append(
                {
                    "cell_id": cid,
                    "status": "completed",
                    "has_exception": r.get("exception") is not None,
                }
            )

        if self._active_cid is not None and self._active_cid not in self._results:
            cells.append(
                {
                    "cell_id": self._active_cid,
                    "status": "running",
                    "has_exception": False,
                }
            )

        return cells

    async def run_cell(self, source: str, timeout: Optional[float] = None) -> Dict[str, object]:
        cid = self.start_cell(source)
        await asyncio.wait_for(self._cell_done.wait(), timeout=timeout)

        out = self.get_current_output()
        return {
            "cell_id": cid,
            "stdout": out.stdout,
            "stderr": out.stderr,
            "result": out.result,
            "exception": self._last_exc,
        }

    def send_stdin(self, chunk: str):
        if not isinstance(chunk, str):
            raise TypeError("stdin payload must be a string")
        self._send_control({"type": "stdin", "chunk": chunk})

    def send_stdin_eof(self):
        self._send_control({"type": "stdin_eof"})

    def cancel_current_cell(self) -> bool:
        if not self._running:
            return False
        self._send_control({"type": "cancel"})
        return True

    def subscribe_events(self) -> asyncio.Queue:
        queue = asyncio.Queue(maxsize=100)
        self._event_subscribers.append(queue)
        return queue

    def unsubscribe_events(self, queue: asyncio.Queue):
        if queue in self._event_subscribers:
            self._event_subscribers.remove(queue)

    async def aclose(self):
        """Teardown blocks by nature, so it runs off the loop.

        The caller bounds the *wait*, not the work: ``asyncio.wait_for`` can stop waiting,
        but the teardown thread finishes on its own — a pipe close or a process wait has
        nothing cancellable in it.
        """
        await asyncio.to_thread(self.close)

    def close(self):
        """Stop the polling reader before closing any descriptors it uses."""
        self._request_reader_stop()
        self._reader.join()
        try:
            self._terminate_process()
        finally:
            self._control.close()

    def _terminate_process(self) -> None:
        """Stop the worker process; ``close()`` closes the pipes once this returns."""
        if self._proc is None:
            return
        if self._isolated_process_group:
            if self._process_group_closed:
                return
            self._process_group_closed = True
            # This runner started its own session; no other execution shares its group.
            for group_signal in (signal.SIGTERM, signal.SIGKILL):
                # Reap an exited group leader before signalling. Darwin reports EPERM
                # for a group containing only an unreaped zombie instead of ESRCH.
                self._proc.poll()
                try:
                    os.killpg(self._proc.pid, group_signal)
                except (ProcessLookupError, PermissionError):
                    break
                if group_signal == signal.SIGTERM:
                    time.sleep(0.1)
            try:
                self._proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=1)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self._proc.kill()
                self._proc.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
