import json
import os
import queue
import signal
import socket
import sys
import threading
import time
import traceback
from contextlib import ExitStack

_control = socket.socket(fileno=int(sys.argv.pop()))
_control.set_inheritable(False)
_send_lock = threading.Lock()


def _detach_control() -> None:
    # CLOEXEC doesn't cover fork without exec. The reader's makefile also
    # holds the socket, so close the actual descriptor in the child.
    if _control.fileno() >= 0:
        os.close(_control.detach())


os.register_at_fork(after_in_child=_detach_control)


def _send(msg: dict, fds: tuple[int, ...] = ()) -> None:
    frame = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8", errors="replace")
    with _send_lock:
        if fds:
            sent = socket.send_fds(_control, [frame], fds)
            frame = frame[sent:]
        if frame:
            _control.sendall(frame)


def _start_cell(cell_id: int) -> None:
    # A background process retains the old write ends. It cannot contribute
    # output to a later cell even if the same interpreter is reused.
    with ExitStack() as pipes:
        readers = []
        for target in (1, 2):
            read_fd, write_fd = os.pipe()
            pipes.callback(os.close, read_fd)
            pipes.callback(os.close, write_fd)
            os.dup2(write_fd, target)
            readers.append(read_fd)
        _send({"type": "cell_start", "cell_id": cell_id}, tuple(readers))


class _QueueReader:
    def __init__(self, in_q: queue.Queue):
        self._queue = in_q
        self._buffer = ""
        self._eof = False

    def _fill_buffer(self) -> None:
        while not self._buffer and not self._eof:
            msg = self._queue.get()
            kind = msg.get("type")
            if kind == "stdin":
                self._buffer += msg.get("chunk", "")
            elif kind == "stdin_eof":
                self._eof = True
                break

    def read(self, size: int = -1) -> str:
        if size == 0:
            return ""
        if size < 0:
            chunks = []
            while True:
                self._fill_buffer()
                if not self._buffer:
                    break
                chunks.append(self._buffer)
                self._buffer = ""
            return "".join(chunks)

        self._fill_buffer()
        if not self._buffer:
            return ""
        chunk = self._buffer[:size]
        self._buffer = self._buffer[size:]
        return chunk

    def readline(self, size: int = -1) -> str:
        if size == 0:
            return ""
        line_parts = []
        remaining = size
        while True:
            self._fill_buffer()
            if not self._buffer:
                break
            chunk = self._buffer
            newline_pos = chunk.find("\n")
            take = len(chunk) if newline_pos == -1 else newline_pos + 1
            if remaining >= 0:
                take = min(take, remaining)
            line_parts.append(chunk[:take])
            self._buffer = chunk[take:]
            if (newline_pos != -1 and take == newline_pos + 1) or (
                remaining >= 0 and take == remaining
            ):
                if remaining >= 0:
                    remaining -= take
                break
            if remaining >= 0:
                remaining -= take
                if remaining <= 0:
                    break
        return "".join(line_parts)

    def readable(self) -> bool:
        return True

    def close(self) -> None:
        self._eof = True


stdin_queue: queue.Queue = queue.Queue()
# Delivers cell-run requests from the reader thread to the main thread.
cell_queue: queue.Queue = queue.Queue()
# Signals the reader thread that the main thread is ready for a new cell.
cell_idle = threading.Event()
cell_idle.set()
_globals = {"__name__": "__main__", "__package__": None}

# The runner starts Python with -u. Python, native code and subprocesses
# write to the same pipes in order, without taking the control channel lock.
sys.stdout.reconfigure(encoding="utf-8", errors="surrogateescape")
sys.stderr.reconfigure(encoding="utf-8", errors="surrogateescape")


def _displayhook(value):
    if value is None or _control.fileno() < 0:
        return
    _send({"type": "result", "repr": repr(value)})


sys.displayhook = _displayhook
sys.stdin = _QueueReader(stdin_queue)


def _run_cell(cell_id: int, source: str, execution_context: str | None = None) -> None:
    cell_idle.clear()
    _start_cell(cell_id)
    t0 = time.perf_counter()
    exc_text = None

    # The parent transports this separately from source and receipts. Each worker
    # runs only one cell at a time; child processes inherit this exact execution.
    os.environ.pop("WORKSPACE_EXECUTION_CONTEXT", None)
    if execution_context:
        os.environ["WORKSPACE_EXECUTION_CONTEXT"] = execution_context
    try:
        try:
            code = compile(source, "<cell>", "single")
        except SyntaxError:
            code = compile(source, "<cell>", "exec")
        exec(code, _globals, _globals)
    except BaseException as exc:
        if _control.fileno() < 0:
            raise  # Preserve the child's exit status, including SystemExit.
        exc_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    finally:
        os.environ.pop("WORKSPACE_EXECUTION_CONTEXT", None)

    # A forked child can return from exec() too. Only the original worker
    # can complete this cell or wait for the next one.
    if _control.fileno() < 0:
        os._exit(0)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    # The parent can submit again as soon as it receives cell_end. Publish
    # readiness first; the main loop still executes queued cells serially.
    cell_idle.set()
    _send(
        {
            "type": "cell_end",
            "cell_id": cell_id,
            "exception": exc_text,
            "timing_ms": round(dt_ms, 3),
        }
    )


def _reader_loop() -> None:
    """Background thread: read control messages from parent and dispatch."""
    with _control.makefile("rb") as control_in:
        for raw in control_in:
            if not raw.strip():
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = msg.get("type")
            if kind == "run_cell":
                if not cell_idle.is_set():
                    _send({"type": "cell_rejected", "cell_id": msg.get("cell_id"), "reason": "busy"})
                else:
                    cell_queue.put(msg)
            elif kind == "stdin":
                stdin_queue.put({"type": "stdin", "chunk": msg.get("chunk", "")})
            elif kind == "stdin_eof":
                stdin_queue.put({"type": "stdin_eof"})
            elif kind == "cancel":
                os.kill(os.getpid(), signal.SIGINT)
            elif kind == "close":
                break
    cell_queue.put(None)  # A close request or EOF stops the main loop.


def main() -> None:
    reader = threading.Thread(target=_reader_loop, daemon=True)
    reader.start()

    # Cells execute in the main thread so that SIGINT naturally raises
    # KeyboardInterrupt, interrupting even C-level blocking calls.
    for msg in iter(cell_queue.get, None):
        _run_cell(int(msg.get("cell_id")), msg.get("source", ""), msg.get("execution_context"))


if __name__ == "__main__":
    with _control:
        main()
