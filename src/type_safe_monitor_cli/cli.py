from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from . import __version__

DEFAULT_ENDPOINT = "https://openrouter.ai/api/v1/decisions"
DEFAULT_MODEL = "typesafe/jev-1.13"
QUESTION = (
    "Does the execution agent need to resume now to continue the user's task correctly? "
    "Return true only when open-ended reasoning or action is needed now. "
    "Return false when the observed work can continue unattended. "
    "If evidence changed outside the retained text and cannot be assessed, return true."
)
# Request timeouts, network failures, and these statuses are usually transient. Other 4xx
# responses (bad key, no credit, unknown model) repeat on every attempt, so they fail at once.
RETRYABLE_HTTP_STATUSES = frozenset({408, 409, 425, 429})


class JevError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool, retry_after: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


@dataclass(frozen=True)
class Snapshot:
    path: Path
    exists: bool
    size: int
    mtime_ns: int
    inode: int
    tail: str
    digest: str
    end_marker_bytes: int
    end_marker_sha256: str

    @property
    def signature(self) -> tuple[bool, int, str]:
        # Content only: touching a file or re-copying identical bytes (rsync, scp) is not new evidence.
        return self.exists, self.size, self.digest

    def as_evidence(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "exists": self.exists,
            "size_bytes": self.size,
            "recent_text": self.tail,
        }


class ByteTail:
    def __init__(self, limit: int):
        self.limit = limit
        self.data = bytearray()
        self.truncated = False

    def append(self, value: bytes) -> None:
        self.data.extend(value)
        if len(self.data) > self.limit:
            del self.data[: len(self.data) - self.limit]
            self.truncated = True

    def clear(self) -> None:
        self.data.clear()
        self.truncated = False

    def text(self) -> str:
        return bytes(self.data).decode("utf-8", errors="replace")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return number


def probability(value: str) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def read_tail(path: Path, limit: int) -> tuple[int, int, int, bytes]:
    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        start = max(0, stat.st_size - limit)
        handle.seek(start)
        data = handle.read(limit)
    # The recorded size ends exactly where the bytes read end, even if a writer appended meanwhile.
    return start + len(data), stat.st_mtime_ns, stat.st_ino, data


def take_snapshot(path: Path, tail_bytes: int) -> Snapshot:
    try:
        size, mtime_ns, inode, data = read_tail(path, tail_bytes)
    except FileNotFoundError:
        return Snapshot(path, False, 0, 0, 0, "", "", 0, "")
    marker = data[-min(len(data), 4096):]
    return Snapshot(
        path=path,
        exists=True,
        size=size,
        mtime_ns=mtime_ns,
        inode=inode,
        tail=data.decode("utf-8", errors="replace"),
        digest=hashlib.sha256(data).hexdigest(),
        end_marker_bytes=len(marker),
        end_marker_sha256=hashlib.sha256(marker).hexdigest(),
    )


def take_snapshots(paths: Sequence[Path], tail_bytes: int) -> tuple[Snapshot, ...]:
    return tuple(take_snapshot(path, tail_bytes) for path in paths)


def snapshot_signature(snapshots: Sequence[Snapshot]) -> tuple[tuple[bool, int, str], ...]:
    return tuple(snapshot.signature for snapshot in snapshots)


def limited_text(text: str, limit: int) -> tuple[str, bool]:
    data = text.encode("utf-8", errors="replace")
    if len(data) <= limit:
        return text, False
    return data[-limit:].decode("utf-8", errors="replace"), True


def prior_file_end_is_unchanged(previous: Snapshot, current: Snapshot) -> bool:
    # Compare bytes, not inodes: rsync and scp mirrors replace the file on every sync, yet a
    # mirrored log that still ends with the previous bytes has only been appended to.
    if previous.end_marker_bytes == 0:
        return previous.size == 0
    try:
        with current.path.open("rb") as handle:
            handle.seek(previous.size - previous.end_marker_bytes)
            marker = handle.read(previous.end_marker_bytes)
    except (FileNotFoundError, OSError):
        return False
    return hashlib.sha256(marker).hexdigest() == previous.end_marker_sha256


def changed_file_evidence(
    previous: Sequence[Snapshot] | None,
    current: Sequence[Snapshot],
    change_bytes: int,
) -> list[dict[str, Any]]:
    before_by_path = {snapshot.path: snapshot for snapshot in previous or ()}
    changes: list[dict[str, Any]] = []
    for snapshot in current:
        before = before_by_path.get(snapshot.path)
        if before is not None and before.signature == snapshot.signature:
            continue
        if not snapshot.exists:
            changes.append({"path": str(snapshot.path), "change": "removed", "text": ""})
            continue
        if before is None or not before.exists:
            text, truncated = limited_text(snapshot.tail, change_bytes)
            changes.append({
                "path": str(snapshot.path),
                "change": "current contents",
                "text": text,
                "truncated": truncated or snapshot.size > len(snapshot.tail.encode("utf-8", errors="replace")),
            })
            continue
        if snapshot.size > before.size and prior_file_end_is_unchanged(before, snapshot):
            added = snapshot.size - before.size
            start = before.size if added <= change_bytes else snapshot.size - change_bytes
            try:
                with snapshot.path.open("rb") as handle:
                    handle.seek(start)
                    data = handle.read(snapshot.size - start)
            except FileNotFoundError:
                data = b""
            changes.append({
                "path": str(snapshot.path),
                "change": "appended",
                "text": data.decode("utf-8", errors="replace"),
                "appended_bytes": added,
                "truncated": added > change_bytes,
            })
            continue
        text, truncated = limited_text(snapshot.tail, change_bytes)
        changes.append({
            "path": str(snapshot.path),
            "change": "rewritten",
            "text": text,
            "truncated": truncated or snapshot.size > len(snapshot.tail.encode("utf-8", errors="replace")),
        })
    return changes


# Short name for callers comparing snapshots directly.
changed_evidence = changed_file_evidence


class NoRedirects(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect carrying a task, evidence or authorization header."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def ask_jev(
    *,
    api_key: str,
    endpoint: str,
    model: str,
    state: dict[str, Any],
    timeout: float,
) -> tuple[float, dict[str, Any], int]:
    headers = {
        "Content-Type": "application/json",
        "User-Agent": f"type-safe-monitor-cli/{__version__}",
    }
    if endpoint == DEFAULT_ENDPOINT:
        headers["Authorization"] = f"Bearer {api_key}"
        opener = urllib.request.build_opener(NoRedirects)
    elif re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]+/decisions", endpoint):
        # Local test fixture. Never give it credentials or use a proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirects)
    else:
        raise JevError("Unsupported decision endpoint", retryable=False)
    if api_key and api_key in json.dumps(state, ensure_ascii=False):
        raise JevError("Refusing to send evidence containing the configured API key", retryable=False)
    body = json.dumps({
        "model": model,
        "state": state,
        "questions": {
            "wake_agent": {
                "type": "noul",
                "instructions": QUESTION,
            }
        },
    }).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers=headers,
    )
    started = time.monotonic()
    result: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

    def request_worker() -> None:
        try:
            with opener.open(request, timeout=timeout) as response:
                result.put(("ok", json.load(response)))
        except urllib.error.HTTPError as exc:
            # Do not copy an echoed request into stderr or the decision log.
            exc.close()
            retryable = exc.code in RETRYABLE_HTTP_STATUSES or exc.code >= 500
            retry_after = parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
            result.put(("error", JevError(f"JEV returned HTTP {exc.code}", retryable=retryable, retry_after=retry_after)))
        except urllib.error.URLError as exc:
            result.put(("error", JevError(f"could not reach JEV: {type(exc.reason).__name__}", retryable=True)))
        except (json.JSONDecodeError, TimeoutError) as exc:
            result.put(("error", JevError(f"invalid response from JEV: {type(exc).__name__}", retryable=True)))
        except Exception as exc:
            result.put(("error", JevError(f"JEV request failed: {type(exc).__name__}", retryable=True)))

    threading.Thread(target=request_worker, daemon=True).start()
    try:
        kind, value = result.get(timeout=timeout)
    except queue.Empty as exc:
        raise JevError(f"JEV request exceeded the {timeout:g}-second deadline", retryable=True) from exc
    if kind == "error":
        raise value
    payload = value

    try:
        answer = payload["answers"]["wake_agent"]["noul"]
        if isinstance(answer, bool):
            raise TypeError("boolean is not a probability")
        wake_probability = float(answer)
    except (KeyError, TypeError, ValueError) as exc:
        raise JevError("JEV response did not contain a wake_agent Noul probability", retryable=True) from exc
    if not 0 <= wake_probability <= 1:
        raise JevError(f"JEV returned an invalid probability: {wake_probability}", retryable=False)
    latency_ms = round((time.monotonic() - started) * 1000)
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    usage = {k: v for k, v in usage.items() if k in {"input_tokens", "output_tokens", "total_tokens", "cost"}
             and type(v) in (int, float) and math.isfinite(v)}
    return wake_probability, usage, latency_ms


def ask_jev_with_retries(args: argparse.Namespace, *, api_key: str, state: dict[str, Any]) -> tuple[float, dict[str, Any], int]:
    """Ride out short JEV outages; a persistent failure still exits 2 after a bounded number of attempts."""
    attempt = 1
    while True:
        try:
            return ask_jev(
                api_key=api_key,
                endpoint=args.endpoint,
                model=args.model,
                state=state,
                timeout=args.request_timeout,
            )
        except JevError as exc:
            final = not exc.retryable or attempt >= args.jev_attempts
            append_jsonl(args.decision_log, {
                "utc": utc_now(),
                "kind": "jev_error",
                "attempt": attempt,
                "retryable": exc.retryable,
                "final": final,
                "error": str(exc)[:500],
            })
            if final:
                raise
            delay = min(args.jev_retry_max_seconds, 2.0 ** attempt)
            if exc.retry_after is not None:
                delay = min(args.jev_retry_max_seconds, max(delay, exc.retry_after))
            if not args.quiet:
                print(f"type-safe-monitor: attempt {attempt} failed ({exc}); retrying in {delay:g}s", file=sys.stderr, flush=True)
            time.sleep(delay)
            attempt += 1


def append_jsonl(path: Path | None, record: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()


def read_text_argument(value: str | None, path: Path | None, label: str) -> str:
    if value is not None:
        return value
    if path is not None:
        try:
            return path.expanduser().read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise RuntimeError(f"could not read {label} file ({exc.strerror or type(exc).__name__})") from exc
    return ""


def source_name(args: argparse.Namespace) -> str:
    if args.log:
        return "files"
    if args.stdin:
        return "stdin"
    if args.stream_command:
        return "stream-command"
    return "probe-command"


def evidence_summary(current: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for item in current:
        summary = {key: value for key, value in item.items() if key not in {"recent_text", "stdout", "stderr"}}
        for key in ("recent_text", "stdout", "stderr"):
            if key in item:
                summary.setdefault(f"{key}_bytes", len(str(item[key]).encode("utf-8", errors="replace")))
        summaries.append(summary)
    return summaries


TIMER_EXIT = 4


class WakeTimers:
    """Wake the agent without JEV when evidence stops changing or the wait runs too long.

    JEV can only judge evidence that changes. A job or log writer that dies silently, or a host
    that sleeps, produces no change, so without these timers the agent would never be woken.
    """

    def __init__(self, args: argparse.Namespace, source: str):
        self.args = args
        self.source = source
        self.started = (time.monotonic(), time.time())
        self.changed = self.started
        self.changed_utc = utc_now()

    @staticmethod
    def _elapsed(mark: tuple[float, float]) -> float:
        # macOS monotonic time pauses while the host sleeps and wall time can be adjusted, so use the larger.
        return max(time.monotonic() - mark[0], time.time() - mark[1])

    def evidence_changed(self) -> None:
        self.changed = (time.monotonic(), time.time())
        self.changed_utc = utc_now()

    def expired(self) -> str | None:
        if self.args.max_wait is not None and self._elapsed(self.started) >= self.args.max_wait:
            return "max-wait"
        if self.args.idle_wake is not None and self._elapsed(self.changed) >= self.args.idle_wake:
            return "idle"
        return None

    def wake(self, reason: str, current: list[dict[str, Any]]) -> int:
        if reason == "idle":
            message = (
                f"No evidence changed for {self.args.idle_wake:g} seconds, so JEV was not consulted. "
                "Check that the job and whatever writes this evidence are still alive before waiting again."
            )
        else:
            message = (
                f"The wait reached its {self.args.max_wait:g}-second limit without a JEV wake. "
                "Inspect the job and wait again if it is healthy."
            )
        output = {
            "type": "type-safe-monitor-timer",
            "reason": reason,
            "source": self.source,
            "message": message,
            "waited_seconds": round(self._elapsed(self.started), 1),
            "seconds_since_evidence_change": round(self._elapsed(self.changed), 1),
            "last_evidence_change_utc": self.changed_utc,
            "jev_decisions": getattr(self.args, "jev_decisions", 0),
            "last_wake_probability": getattr(self.args, "last_wake_probability", None),
            "evidence": evidence_summary(current),
        }
        append_jsonl(self.args.decision_log, {"utc": utc_now(), "kind": "timer_wake", **{k: v for k, v in output.items() if k != "message"}})
        print(json.dumps(output, indent=2, sort_keys=True), flush=True)
        return TIMER_EXIT


def judge(
    args: argparse.Namespace,
    *,
    api_key: str,
    task: str,
    context: str,
    source: str,
    current: list[dict[str, Any]],
    changes: list[dict[str, Any]],
) -> bool:
    # Only the local result needs the original filenames. Retain the same
    # alias for each log across snapshots, including partial change sets.
    remote_current, remote_changes = current, changes
    if source == "files":
        aliases = {item["path"]: f"log-{i}" for i, item in enumerate(current, 1)}
        remote_current = [dict(item, path=aliases[item["path"]]) for item in current]
        remote_changes = [dict(item, path=aliases[item["path"]]) for item in changes]
    state = {
        "user_task": task,
        "agent_context": context or "No additional agent context was supplied.",
        "evidence_source": source,
        "current_job_evidence": remote_current,
        "evidence_change": remote_changes,
    }
    wake_probability, usage, latency_ms = ask_jev_with_retries(args, api_key=api_key, state=state)
    args.jev_decisions = getattr(args, "jev_decisions", 0) + 1
    args.last_wake_probability = wake_probability
    record = {
        "utc": utc_now(),
        "kind": "jev_decision",
        "source": source,
        "model": args.model,
        "wake_probability": wake_probability,
        "threshold": args.threshold,
        "latency_ms": latency_ms,
        "usage": usage,
        "evidence": evidence_summary(current),
    }
    append_jsonl(args.decision_log, record)
    if wake_probability < args.threshold:
        return False
    output = {
        "type": "type-safe-monitor-wake",
        "source": source,
        "wake_probability": wake_probability,
        "threshold": args.threshold,
        "model": args.model,
        "changed_evidence": changes,
        "usage": usage,
        "latency_ms": latency_ms,
    }
    print(json.dumps(output, indent=2, sort_keys=True), flush=True)
    return True


def wait_files(args: argparse.Namespace, api_key: str, task: str, context: str) -> int:
    logs = tuple(path.expanduser().resolve() for path in args.log)
    if args.decision_log is not None and args.decision_log in logs:
        raise RuntimeError("the decision log cannot also be a watched log")

    previous: tuple[Snapshot, ...] | None = None
    evaluated_signature: tuple[tuple[bool, int, str], ...] | None = None
    candidate_signature: tuple[tuple[bool, int, str], ...] | None = None
    last_change = 0.0
    batch_started: float | None = None
    timers = WakeTimers(args, "files")

    if not args.quiet:
        print(f"TypeSafe Monitor is watching {len(logs)} log file(s)", file=sys.stderr, flush=True)

    while True:
        now = time.monotonic()
        current = take_snapshots(logs, args.tail_bytes)
        signature = snapshot_signature(current)
        any_evidence = any(snapshot.exists for snapshot in current)
        had_evidence = previous is not None and any(snapshot.exists for snapshot in previous)
        if signature != candidate_signature:
            candidate_signature = signature
            last_change = now
            timers.evidence_changed()
            if (any_evidence or had_evidence) and signature != evaluated_signature and batch_started is None:
                batch_started = now
        if signature == evaluated_signature or not (any_evidence or had_evidence):
            batch_started = None
        settled = now - last_change >= args.settle_seconds
        batch_due = batch_started is not None and now - batch_started >= args.max_batch_seconds
        ready = settled or batch_due

        if ready and (any_evidence or had_evidence) and signature != evaluated_signature:
            changes = changed_file_evidence(previous, current, args.change_bytes)
            if judge(
                args,
                api_key=api_key,
                task=task,
                context=context,
                source="files",
                current=[snapshot.as_evidence() for snapshot in current],
                changes=changes,
            ):
                return 0
            evaluated_signature = signature
            previous = current
            batch_started = None

        if reason := timers.expired():
            return timers.wake(reason, [snapshot.as_evidence() for snapshot in current])
        time.sleep(args.poll_seconds)


def stream_reader(handle: BinaryIO, events: queue.Queue[tuple[str, Any]]) -> None:
    try:
        descriptor = handle.fileno()
        while True:
            chunk = os.read(descriptor, 4096)
            if not chunk:
                break
            events.put(("data", chunk))
    except Exception as exc:
        events.put(("reader-error", f"{type(exc).__name__}: {exc}"))
    finally:
        events.put(("eof", None))


def shell_executable() -> str | None:
    if os.name == "nt":
        return None  # subprocess uses %COMSPEC% (cmd.exe) for shell=True
    return os.environ.get("SHELL") or "/bin/sh"


def observer_environment() -> dict[str, str]:
    # Observer output can reach the decision service. Keep its API key out of the child environment.
    return {key: value for key, value in os.environ.items() if key != "OPENROUTER_API_KEY"}


def start_stream_command(command: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        command,
        shell=True,
        executable=shell_executable(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=observer_environment(),
    )


def process_group_exists(group_id: int) -> bool:
    try:
        os.killpg(group_id, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def stop_process(process: subprocess.Popen[Any], grace_seconds: float = 1.0) -> None:
    if os.name == "nt":
        # Windows has no process groups here; taskkill /T stops the observer and its descendants.
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return
    group_id = process.pid
    try:
        os.killpg(group_id, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        process.poll()  # Reap the leader so only live descendants keep the group around.
        if not process_group_exists(group_id):
            break
        time.sleep(0.02)
    if process_group_exists(group_id):
        try:
            os.killpg(group_id, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def stream_change(source: str, pending: ByteTail) -> list[dict[str, Any]]:
    return [{
        "source": source,
        "change": "stream data",
        "text": pending.text(),
        "truncated": pending.truncated,
    }]


def wait_stream(
    args: argparse.Namespace,
    api_key: str,
    task: str,
    context: str,
    *,
    command: str | None,
) -> int:
    source = "stream-command" if command else "stdin"
    recent = ByteTail(args.tail_bytes)
    pending = ByteTail(args.change_bytes)
    process: subprocess.Popen[bytes] | None = None
    timers = WakeTimers(args, source)
    # A restarted watcher that prints exactly what its previous run printed has shown nothing new.
    previous_run: bytes | None = None
    run_output: bytearray | None = None

    def repeats_previous_run(ended: bool) -> bool:
        if run_output is None or previous_run is None:
            return False
        so_far = bytes(run_output)
        return so_far == previous_run if ended else previous_run.startswith(so_far)

    def record_run_output(data: bytes) -> None:
        nonlocal run_output
        if run_output is not None:
            run_output.extend(data)
            if len(run_output) > args.tail_bytes:
                run_output = None

    if not args.quiet:
        label = "a command stream" if command else "standard input"
        print(f"TypeSafe Monitor is waiting on {label}", file=sys.stderr, flush=True)

    try:
        while True:
            events: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=256)
            if command:
                process = start_stream_command(command)
                assert process.stdout is not None
                handle = process.stdout
            else:
                handle = sys.stdin.buffer
            threading.Thread(target=stream_reader, args=(handle, events), daemon=True).start()

            pending_started: float | None = None
            last_data: float | None = None
            ended = False
            reader_error: str | None = None
            run_output = bytearray() if command and args.restart_stream else None

            while True:
                now = time.monotonic()
                deadlines = [args.poll_seconds]
                if pending_started is not None and last_data is not None:
                    deadlines.append(max(0.0, args.settle_seconds - (now - last_data)))
                    deadlines.append(max(0.0, args.max_batch_seconds - (now - pending_started)))
                timeout = min(deadlines)
                try:
                    kind, value = events.get(timeout=timeout)
                except queue.Empty:
                    kind, value = "tick", None

                now = time.monotonic()
                if kind == "data":
                    data = value
                    recent.append(data)
                    pending.append(data)
                    if pending_started is None:
                        pending_started = now
                    last_data = now
                    record_run_output(data)
                    if not repeats_previous_run(ended):
                        timers.evidence_changed()
                elif kind == "reader-error":
                    reader_error = str(value)
                elif kind == "eof":
                    ended = True
                    exit_record: dict[str, Any] = {"type": "evidence-stream-ended"}
                    if process is not None:
                        # EOF and process exit can arrive in either order. Only record a
                        # live process if it outlasts the existing shutdown grace period.
                        was_running = False
                        try:
                            process.wait(timeout=0.1)
                        except subprocess.TimeoutExpired:
                            was_running = True
                            stop_process(process)
                        exit_record["returncode"] = process.returncode
                        exit_record["process_still_running"] = was_running
                    if reader_error:
                        exit_record["reader_error"] = reader_error
                    data = (json.dumps(exit_record, sort_keys=True) + "\n").encode()
                    recent.append(data)
                    pending.append(data)
                    if pending_started is None:
                        pending_started = now
                    last_data = 0.0
                    record_run_output(data)
                    if not repeats_previous_run(ended):
                        timers.evidence_changed()

                settled = pending_started is not None and last_data is not None and now - last_data >= args.settle_seconds
                batch_due = pending_started is not None and now - pending_started >= args.max_batch_seconds
                if pending.data and (settled or batch_due or ended) and repeats_previous_run(ended):
                    pending.clear()
                    pending_started = None
                    last_data = None
                elif pending.data and (settled or batch_due or ended):
                    changes = stream_change(source, pending)
                    current = [{
                        "source": source,
                        "recent_text": recent.text(),
                        "truncated": recent.truncated,
                        "stream_open": not ended,
                    }]
                    if judge(
                        args,
                        api_key=api_key,
                        task=task,
                        context=context,
                        source=source,
                        current=current,
                        changes=changes,
                    ):
                        if process is not None:
                            stop_process(process)
                        return 0
                    pending.clear()
                    pending_started = None
                    last_data = None

                if reason := timers.expired():
                    return timers.wake(reason, [{
                        "source": source,
                        "recent_text": recent.text(),
                        "stream_open": not ended,
                    }])

                if ended and not pending.data:
                    if process is not None:
                        stop_process(process)
                    if command and args.restart_stream:
                        previous_run = bytes(run_output) if run_output is not None else None
                        time.sleep(args.restart_seconds)
                        process = None
                        break
                    message = {
                        "type": "type-safe-monitor-source-ended",
                        "source": source,
                        "message": "The evidence source ended after JEV declined to wake the agent.",
                    }
                    print(json.dumps(message, sort_keys=True), file=sys.stderr, flush=True)
                    return 3
    finally:
        if process is not None:
            stop_process(process)


def temporary_file_facts(handle: BinaryIO, limit: int) -> tuple[bytes, int, str]:
    size = handle.seek(0, os.SEEK_END)
    handle.seek(0)
    digest = hashlib.sha256()
    while chunk := handle.read(65_536):
        digest.update(chunk)
    handle.seek(max(0, size - limit))
    return handle.read(), size, digest.hexdigest()


def run_probe(command: str, timeout: float, tail_bytes: int) -> dict[str, Any]:
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        process = subprocess.Popen(
            command,
            shell=True,
            executable=shell_executable(),
            stdout=stdout_file,
            stderr=stderr_file,
            start_new_session=True,
            env=observer_environment(),
        )
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stop_process(process)
        except BaseException:
            stop_process(process)
            raise
        else:
            # A read-only probe must not leave background descendants behind.
            stop_process(process)
        stdout_tail, stdout_size, stdout_sha256 = temporary_file_facts(stdout_file, tail_bytes)
        stderr_tail, stderr_size, stderr_sha256 = temporary_file_facts(stderr_file, tail_bytes)
    return {
        "source": "probe-command",
        "returncode": process.returncode,
        "timed_out": timed_out,
        "stdout": stdout_tail.decode("utf-8", errors="replace"),
        "stderr": stderr_tail.decode("utf-8", errors="replace"),
        "stdout_bytes": stdout_size,
        "stderr_bytes": stderr_size,
        "stdout_sha256": stdout_sha256,
        "stderr_sha256": stderr_sha256,
        "stdout_truncated": stdout_size > tail_bytes,
        "stderr_truncated": stderr_size > tail_bytes,
    }


def hidden_probe_changes(previous: dict[str, Any] | None, current: dict[str, Any]) -> list[dict[str, Any]]:
    if previous is None:
        return []
    hidden = []
    for channel in ("stdout", "stderr"):
        hash_key = f"{channel}_sha256"
        if (
            previous.get(hash_key) != current.get(hash_key)
            and previous.get(channel) == current.get(channel)
            and (previous.get(f"{channel}_truncated") or current.get(f"{channel}_truncated"))
        ):
            hidden.append({
                "channel": channel,
                "previous_sha256": previous.get(hash_key),
                "current_sha256": current.get(hash_key),
                "message": "Content changed outside the retained text; agent inspection is required.",
            })
    return hidden


def wait_probe(args: argparse.Namespace, api_key: str, task: str, context: str) -> int:
    command = args.probe_command
    previous_digest: str | None = None
    previous_evidence: dict[str, Any] | None = None
    timers = WakeTimers(args, "probe-command")
    if not args.quiet:
        print("TypeSafe Monitor is waiting on a probe", file=sys.stderr, flush=True)

    while True:
        evidence = run_probe(command, args.probe_timeout, args.tail_bytes)
        # Content hashes are only needed for local change detection.
        report = {k: v for k, v in evidence.items() if not k.endswith("_sha256")}
        encoded = json.dumps(evidence, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        if digest != previous_digest:
            timers.evidence_changed()
            unseen = hidden_probe_changes(previous_evidence, evidence)
            text, truncated = limited_text(json.dumps(report, sort_keys=True), args.change_bytes)
            changes = [{
                "source": "probe-command",
                "change": "probe result",
                "text": text,
                "truncated": truncated,
                "unseen_changes": [{"channel": item["channel"], "message": item["message"]} for item in unseen],
            }]
            if judge(
                args,
                api_key=api_key,
                task=task,
                context=context,
                source="probe-command",
                current=[report],
                changes=changes,
            ):
                return 0
            previous_digest = digest
            previous_evidence = evidence
        if reason := timers.expired():
            return timers.wake(reason, [report])
        time.sleep(args.probe_seconds)


def wait(args: argparse.Namespace) -> int:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    if os.getenv("JEV_ENDPOINT", DEFAULT_ENDPOINT) != DEFAULT_ENDPOINT:
        raise RuntimeError("Custom JEV_ENDPOINT is unsupported. Unset it to use OpenRouter.")
    args.decision_log = args.decision_log.expanduser().resolve() if args.decision_log else None
    task = read_text_argument(args.task, args.task_file, "task")
    if not task.strip():
        raise RuntimeError("the task cannot be empty")
    context_parts = list(args.context)
    for path in args.context_file:
        context_parts.append(read_text_argument(None, path, "context"))
    context = "\n\n".join(part for part in context_parts if part)

    if not args.quiet:
        print("Decisions use OpenRouter. Provide only sanitized task, context and evidence.", file=sys.stderr)
    if args.log:
        return wait_files(args, api_key, task, context)
    if args.stdin:
        return wait_stream(args, api_key, task, context, command=None)
    if args.stream_command:
        return wait_stream(args, api_key, task, context, command=args.stream_command)
    return wait_probe(args, api_key, task, context)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="type-safe-monitor",
        description="Block until JEV decides that new job evidence needs the agent.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    wait_parser = subparsers.add_parser(
        "wait", help="wait for a decision based on changing evidence",
        description="Sends the task, context and recent evidence to OpenRouter. Use only sanitized inputs. "
                    "Command modes run your shell commands with your permissions.",
    )

    sources = wait_parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--log", type=Path, action="append", help="local log file to watch; repeat for more files")
    sources.add_argument("--stdin", action="store_true", help="consume a JSONL or text stream from standard input")
    sources.add_argument("--stream-command", help="run a trusted command and consume its stdout and stderr stream")
    sources.add_argument("--probe-command", help="run a trusted command repeatedly and compare its output")

    task_group = wait_parser.add_mutually_exclusive_group(required=True)
    task_group.add_argument("--task", help="the user's requested outcome")
    task_group.add_argument("--task-file", type=Path, help="file containing the user's requested outcome")
    wait_parser.add_argument("--context", action="append", default=[], help="plain-text agent context; repeat to add context")
    wait_parser.add_argument("--context-file", type=Path, action="append", default=[], help="file containing additional context")
    wait_parser.add_argument("--threshold", type=probability, default=0.5, help="wake at or above this probability (default: 0.5)")
    wait_parser.add_argument("--poll-seconds", type=positive_float, default=0.5, help="file and stream polling interval (default: 0.5)")
    wait_parser.add_argument("--settle-seconds", type=positive_float, default=1.0, help="batch writes before asking JEV (default: 1.0)")
    wait_parser.add_argument("--max-batch-seconds", type=positive_float, default=15.0, help="maximum wait before judging a busy stream (default: 15)")
    wait_parser.add_argument("--probe-seconds", type=positive_float, default=30.0, help="seconds between probe commands (default: 30)")
    wait_parser.add_argument("--probe-timeout", type=positive_float, default=60.0, help="probe command timeout (default: 60)")
    wait_parser.add_argument("--restart-stream", action="store_true", help="restart a stream command after it exits and JEV declines to wake")
    wait_parser.add_argument("--restart-seconds", type=positive_float, default=1.0, help="delay before restarting a stream command (default: 1)")
    wait_parser.add_argument("--tail-bytes", type=positive_int, default=200_000, help="recent bytes sent to JEV (default: 200000)")
    wait_parser.add_argument("--change-bytes", type=positive_int, default=50_000, help="maximum changed bytes returned on wake (default: 50000)")
    wait_parser.add_argument("--idle-wake", type=positive_float, metavar="SECONDS", help=f"exit {TIMER_EXIT} without asking JEV when the evidence has not changed for this long")
    wait_parser.add_argument("--max-wait", type=positive_float, metavar="SECONDS", help=f"exit {TIMER_EXIT} without asking JEV once the wait has lasted this long")
    wait_parser.add_argument("--request-timeout", type=positive_float, default=30.0, help="JEV request timeout (default: 30)")
    wait_parser.add_argument("--jev-attempts", type=positive_int, default=5, help="attempts per JEV decision before exiting 2 on timeouts, network errors, 408/409/425/429, or 5xx (default: 5)")
    wait_parser.add_argument("--jev-retry-max-seconds", type=positive_float, default=60.0, help="longest pause between JEV attempts, including Retry-After (default: 60)")
    wait_parser.add_argument("--model", default=os.environ.get("JEV_MODEL", DEFAULT_MODEL), help=f"JEV model (default: {DEFAULT_MODEL})")
    wait_parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help=argparse.SUPPRESS)
    wait_parser.add_argument("--decision-log", type=Path, help="optional JSONL audit log for JEV decisions")
    wait_parser.add_argument("--quiet", action="store_true", help="do not print the waiting message to stderr")
    wait_parser.set_defaults(handler=wait)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    previous_handlers: dict[signal.Signals, Any] = {}
    received: list[int] = []

    def interrupt(signum: int, frame: Any) -> None:
        # A supervisor may send SIGTERM more than once. A second KeyboardInterrupt would abort cleanup
        # of the observer command or escape the handlers below, so only the first signal interrupts.
        if received:
            return
        received.append(signum)
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGHUP", "SIGINT"):
            member = getattr(signal, name, None)
            if member is not None:
                previous_handlers[member] = signal.signal(member, interrupt)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        if received:
            return 130
        # Avoid a traceback containing full paths or local command details.
        print(f"type-safe-monitor: I/O error ({exc.strerror or type(exc).__name__})", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        if received:
            # An interrupt inside a lock or queue wait can surface as "release unlocked lock".
            return 130
        print(f"type-safe-monitor: {exc}", file=sys.stderr)
        return 2
    finally:
        # After a signal the process is exiting; restoring default handlers would let the repeated
        # SIGTERM kill it before it returns 130.
        if not received:
            for member, handler in previous_handlers.items():
                signal.signal(member, handler)


if __name__ == "__main__":
    raise SystemExit(main())
