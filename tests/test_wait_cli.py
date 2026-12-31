from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from type_safe_monitor_cli.cli import changed_evidence, evidence_summary, hidden_probe_changes, run_probe, take_snapshots


def fixture_environment() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("JEV_ENDPOINT", "JEV_MODEL", "OPENROUTER_API_KEY"):
        env.pop(key, None)
    return env


class DecisionServer:
    """Fake JEV. A float answers with that probability; an int replies with that HTTP error status."""

    def __init__(self, probabilities: list[float | int]):
        self.probabilities = iter(probabilities)
        self.requests: list[dict] = []
        self.received_authorization = False
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                if self.headers.get("Authorization"):
                    owner.received_authorization = True
                size = int(self.headers["Content-Length"])
                owner.requests.append(json.loads(self.rfile.read(size)))
                probability = next(owner.probabilities)
                if isinstance(probability, int):
                    error = json.dumps({"error": {"code": probability, "message": "echoed-test-content"}}).encode()
                    self.send_response(probability)
                    self.send_header("Retry-After", "0")
                    self.send_header("Content-Length", str(len(error)))
                    self.end_headers()
                    self.wfile.write(error)
                    return
                body = json.dumps({
                    "answers": {"wake_agent": {"noul": probability}},
                    "usage": {"input_tokens": 10, "output_tokens": 2, "cost": 0.000001},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def endpoint(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}/decisions"

    def __enter__(self) -> "DecisionServer":
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def wait_for_requests(server: DecisionServer, count: int, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while len(server.requests) < count and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(server.requests) >= count


def run_cli(arguments: list[str], endpoint: str, timeout: float = 10, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = fixture_environment()
    env["OPENROUTER_API_KEY"] = "test-key"
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", "type_safe_monitor_cli.cli", "wait", *arguments, "--endpoint", endpoint, "--quiet"],
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout,
    )


def test_wait_blocks_after_no_and_returns_changed_evidence_on_wake(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    decision_log = tmp_path / "decisions.jsonl"
    job_log.write_text("step 1: healthy\n")

    with DecisionServer([0.12, 0.82]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "type_safe_monitor_cli.cli",
                "wait",
                "--log",
                str(job_log),
                "--task",
                "Train the model and verify the final result.",
                "--context",
                "The training command is already running.",
                "--endpoint",
                server.endpoint,
                "--poll-seconds",
                "0.05",
                "--settle-seconds",
                "0.05",
                "--decision-log",
                str(decision_log),
                "--quiet",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            wait_for_requests(server, 1)
            time.sleep(0.15)
            assert process.poll() is None
            with job_log.open("a") as handle:
                handle.write("step 2: training complete\n")
            stdout, stderr = process.communicate(timeout=5)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    assert process.returncode == 0, stderr
    wake = json.loads(stdout)
    assert wake["type"] == "type-safe-monitor-wake"
    assert wake["wake_probability"] == 0.82
    assert wake["changed_evidence"][0]["change"] == "appended"
    assert wake["changed_evidence"][0]["text"] == "step 2: training complete\n"

    assert len(server.requests) == 2
    assert not server.received_authorization
    assert str(job_log.resolve()) not in json.dumps(server.requests)
    for request in server.requests:
        assert request["state"]["current_job_evidence"][0]["path"] == "log-1"
        assert request["state"]["evidence_change"][0]["path"] == "log-1"
    assert wake["changed_evidence"][0]["path"] == str(job_log.resolve())
    assert server.requests[0]["state"]["user_task"] == "Train the model and verify the final result."
    assert server.requests[0]["state"]["agent_context"] == "The training command is already running."
    records = [json.loads(line) for line in decision_log.read_text().splitlines()]
    assert [record["wake_probability"] for record in records] == [0.12, 0.82]


def test_stdin_stream_blocks_then_wakes(tmp_path: Path) -> None:
    with DecisionServer([0.08, 0.91]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "type_safe_monitor_cli.cli",
                "wait",
                "--stdin",
                "--task",
                "Run the job to completion and handle failures.",
                "--endpoint",
                server.endpoint,
                "--poll-seconds",
                "0.02",
                "--settle-seconds",
                "0.05",
                "--max-batch-seconds",
                "0.2",
                "--quiet",
            ],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            assert process.stdin is not None
            process.stdin.write('{"status":"running"}\n')
            process.stdin.flush()
            wait_for_requests(server, 1)
            assert process.poll() is None
            process.stdin.write('{"status":"failed","error":"CUDA OOM"}\n')
            process.stdin.flush()
            stdout, stderr = process.communicate(timeout=5)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    assert process.returncode == 0, stderr
    wake = json.loads(stdout)
    assert wake["source"] == "stdin"
    assert wake["wake_probability"] == 0.91
    assert "CUDA OOM" in wake["changed_evidence"][0]["text"]


def test_stream_command_consumes_stdout(tmp_path: Path) -> None:
    emitter = tmp_path / "emit.py"
    emitter.write_text(
        "import time\n"
        "print('healthy progress', flush=True)\n"
        "time.sleep(0.3)\n"
        "print('fatal worker crash', flush=True)\n"
    )
    command = shlex.join([sys.executable, str(emitter)])

    with DecisionServer([0.11, 0.88]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "type_safe_monitor_cli.cli",
                "wait",
                "--stream-command",
                command,
                "--task",
                "Watch the worker and handle failures.",
                "--endpoint",
                server.endpoint,
                "--poll-seconds",
                "0.02",
                "--settle-seconds",
                "0.05",
                "--max-batch-seconds",
                "0.2",
                "--quiet",
            ],
            text=True,
            capture_output=True,
            env=env,
            timeout=5,
        )

    assert result.returncode == 0, result.stderr
    wake = json.loads(result.stdout)
    assert wake["source"] == "stream-command"
    assert "fatal worker crash" in wake["changed_evidence"][0]["text"]
    assert len(server.requests) == 2


def test_stream_command_judges_flushed_text_without_newline(tmp_path: Path) -> None:
    emitter = tmp_path / "partial.py"
    emitter.write_text(
        "import sys, time\n"
        "sys.stdout.write('fatal without newline')\n"
        "sys.stdout.flush()\n"
        "time.sleep(10)\n"
    )
    command = shlex.join([sys.executable, str(emitter)])

    with DecisionServer([0.93]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        started = time.monotonic()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "type_safe_monitor_cli.cli",
                "wait",
                "--stream-command",
                command,
                "--task",
                "Handle worker failures.",
                "--endpoint",
                server.endpoint,
                "--poll-seconds",
                "0.02",
                "--settle-seconds",
                "0.05",
                "--quiet",
            ],
            text=True,
            capture_output=True,
            env=env,
            timeout=5,
        )
        elapsed = time.monotonic() - started

    assert result.returncode == 0, result.stderr
    assert elapsed < 5
    assert "fatal without newline" in json.loads(result.stdout)["changed_evidence"][0]["text"]


def test_stream_eof_does_not_wait_for_living_process(tmp_path: Path) -> None:
    emitter = tmp_path / "closed.py"
    emitter.write_text(
        "import os, time\n"
        "os.close(1)\n"
        "os.close(2)\n"
        "time.sleep(10)\n"
    )
    command = shlex.join([sys.executable, str(emitter)])

    with DecisionServer([0.94]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "type_safe_monitor_cli.cli",
                "wait",
                "--stream-command",
                command,
                "--task",
                "Handle a lost evidence stream.",
                "--endpoint",
                server.endpoint,
                "--poll-seconds",
                "0.02",
                "--settle-seconds",
                "0.05",
                "--quiet",
            ],
            text=True,
            capture_output=True,
            env=env,
            timeout=5,
        )

    assert result.returncode == 0, result.stderr
    change = json.loads(result.stdout)["changed_evidence"][0]["text"]
    assert "evidence-stream-ended" in change
    assert json.loads(change)["process_still_running"] is True
    assert "command_sha256" not in change


def test_probe_command_judges_only_changed_results(tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    status.write_text('{"status":"running"}\n')
    command = shlex.join(["/bin/cat", str(status)])

    with DecisionServer([0.09, 0.9]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "type_safe_monitor_cli.cli",
                "wait",
                "--probe-command",
                command,
                "--probe-seconds",
                "0.05",
                "--probe-timeout",
                "1",
                "--task",
                "Monitor the experiment and handle terminal states.",
                "--endpoint",
                server.endpoint,
                "--quiet",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            wait_for_requests(server, 1)
            time.sleep(0.15)
            assert len(server.requests) == 1
            status.write_text('{"status":"complete"}\n')
            stdout, stderr = process.communicate(timeout=5)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    assert process.returncode == 0, stderr
    wake = json.loads(stdout)
    assert wake["source"] == "probe-command"
    assert "complete" in wake["changed_evidence"][0]["text"]
    assert len(server.requests) == 2


def test_probe_timeout_is_hard_even_when_child_ignores_sigterm(tmp_path: Path) -> None:
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text(
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "time.sleep(10)\n"
    )
    command = shlex.join([sys.executable, str(sleeper)])

    with DecisionServer([0.95]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        started = time.monotonic()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "type_safe_monitor_cli.cli",
                "wait",
                "--probe-command",
                command,
                "--probe-timeout",
                "0.1",
                "--task",
                "Handle a failed status probe.",
                "--endpoint",
                server.endpoint,
                "--quiet",
            ],
            text=True,
            capture_output=True,
            env=env,
            timeout=5,
        )
        elapsed = time.monotonic() - started

    assert result.returncode == 0, result.stderr
    assert elapsed < 5
    assert '"timed_out": true' in json.loads(result.stdout)["changed_evidence"][0]["text"]


def test_continuously_written_file_reaches_max_batch_deadline(tmp_path: Path) -> None:
    job_log = tmp_path / "busy.log"
    job_log.write_text("fatal worker state\n")
    writing = True

    def writer() -> None:
        counter = 0
        while writing:
            with job_log.open("a") as handle:
                handle.write(f"tick {counter}\n")
            counter += 1
            time.sleep(0.01)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        with DecisionServer([0.9]) as server:
            env = fixture_environment()
            env["OPENROUTER_API_KEY"] = "test-key"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "type_safe_monitor_cli.cli",
                    "wait",
                    "--log",
                    str(job_log),
                    "--task",
                    "Handle the failed worker.",
                    "--endpoint",
                    server.endpoint,
                    "--poll-seconds",
                    "0.02",
                    # The settle timer cannot fire before max-wait. A successful
                    # decision therefore requires the max-batch deadline, even
                    # when starting a Python process takes longer on a busy host.
                    "--settle-seconds",
                    "60",
                    "--max-wait",
                    "2",
                    "--max-batch-seconds",
                    "0.15",
                    "--quiet",
                ],
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
            )
    finally:
        writing = False
        thread.join()

    assert result.returncode == 0, result.stderr
    assert "fatal worker state" in json.loads(result.stdout)["changed_evidence"][0]["text"]


def test_probe_hash_detects_changes_before_retained_tail(tmp_path: Path) -> None:
    status = tmp_path / "large-status.txt"
    status.write_text("A" * 100 + "same-tail")
    command = shlex.join(["/bin/cat", str(status)])
    first = run_probe(command, timeout=1, tail_bytes=9)
    status.write_text("B" * 100 + "same-tail")
    second = run_probe(command, timeout=1, tail_bytes=9)

    assert first["stdout"] == second["stdout"] == "same-tail"
    assert first["stdout_sha256"] != second["stdout_sha256"]
    assert first["stdout_bytes"] == second["stdout_bytes"] == 109
    assert evidence_summary([first])[0]["stdout_bytes"] == 109
    hidden = hidden_probe_changes(first, second)
    assert hidden[0]["channel"] == "stdout"
    assert hidden[0]["previous_sha256"] == first["stdout_sha256"]
    assert hidden[0]["current_sha256"] == second["stdout_sha256"]


def test_probe_removes_background_descendants(tmp_path: Path) -> None:
    spawner = tmp_path / "spawner.py"
    spawner.write_text(
        "import subprocess\n"
        "child = subprocess.Popen(['sleep', '10'])\n"
        "print(child.pid, flush=True)\n"
    )
    command = shlex.join([sys.executable, str(spawner)])

    evidence = run_probe(command, timeout=1, tail_bytes=100)
    child_pid = int(evidence["stdout"].strip())
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        raise AssertionError(f"probe descendant {child_pid} survived")


def test_larger_replacement_is_not_misreported_as_append(tmp_path: Path) -> None:
    path = tmp_path / "job.log"
    path.write_text("healthy\n")
    before = take_snapshots([path], 100)
    replacement = tmp_path / "replacement.log"
    replacement.write_text("fatal replacement contents\n")
    os.replace(replacement, path)
    after = take_snapshots([path], 100)

    changes = changed_evidence(before, after, 100)

    assert changes[0]["change"] == "rewritten"
    assert changes[0]["text"] == "fatal replacement contents\n"


def test_changed_evidence_reports_truncation_and_rewrite(tmp_path: Path) -> None:
    path = tmp_path / "job.log"
    path.write_text("old\n")
    before = take_snapshots([path], 100)
    path.write_text("new\n")
    after = take_snapshots([path], 100)

    changes = changed_evidence(before, after, 100)

    assert changes == [{
        "path": str(path),
        "change": "rewritten",
        "text": "new\n",
        "truncated": False,
    }]


def test_missing_api_key_fails_instead_of_sleeping(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    job_log.write_text("running\n")
    env = fixture_environment()
    env.pop("OPENROUTER_API_KEY", None)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "type_safe_monitor_cli.cli",
            "wait",
            "--log",
            str(job_log),
            "--task",
            "Finish the job.",
            "--quiet",
        ],
        text=True,
        capture_output=True,
        env=env,
        timeout=5,
    )

    assert result.returncode == 2
    assert "OPENROUTER_API_KEY is not set" in result.stderr
    assert result.stdout == ""


def test_transient_jev_errors_are_retried_before_judging(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    job_log.write_text("fatal: CUDA out of memory\n")
    decision_log = tmp_path / "decisions.jsonl"

    with DecisionServer([429, 503, 0.9]) as server:
        result = run_cli([
            "--log", str(job_log),
            "--task", "Handle failures.",
            "--poll-seconds", "0.05",
            "--settle-seconds", "0.05",
            "--jev-retry-max-seconds", "0.05",
            "--decision-log", str(decision_log),
        ], server.endpoint)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["wake_probability"] == 0.9
    assert len(server.requests) == 3
    records = [json.loads(line) for line in decision_log.read_text().splitlines()]
    assert [record["kind"] for record in records] == ["jev_error", "jev_error", "jev_decision"]
    assert [record["final"] for record in records[:2]] == [False, False]


def test_non_retryable_jev_error_exits_without_retrying(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    job_log.write_text("running\n")

    with DecisionServer([401, 0.9]) as server:
        result = run_cli([
            "--log", str(job_log),
            "--task", "Finish the job.",
            "--poll-seconds", "0.05",
            "--settle-seconds", "0.05",
            "--jev-retry-max-seconds", "0.05",
        ], server.endpoint)

    assert result.returncode == 2
    assert "HTTP 401" in result.stderr
    assert "echoed-test-content" not in result.stderr
    assert result.stdout == ""
    assert len(server.requests) == 1


def test_persistent_jev_outage_exits_after_bounded_attempts(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    job_log.write_text("running\n")

    with DecisionServer([503, 503, 503, 0.9]) as server:
        result = run_cli([
            "--log", str(job_log),
            "--task", "Finish the job.",
            "--poll-seconds", "0.05",
            "--settle-seconds", "0.05",
            "--jev-attempts", "3",
            "--jev-retry-max-seconds", "0.05",
        ], server.endpoint)

    assert result.returncode == 2
    assert "HTTP 503" in result.stderr
    assert len(server.requests) == 3


def test_idle_wake_returns_when_evidence_stops_changing(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    job_log.write_text("step 7: healthy\n")
    decision_log = tmp_path / "decisions.jsonl"

    with DecisionServer([0.1]) as server:
        started = time.monotonic()
        result = run_cli([
            "--log", str(job_log),
            "--task", "Train the model.",
            "--poll-seconds", "0.05",
            "--settle-seconds", "0.05",
            "--idle-wake", "0.6",
            "--decision-log", str(decision_log),
        ], server.endpoint)
        elapsed = time.monotonic() - started

    assert result.returncode == 4, result.stderr
    assert 0.6 <= elapsed < 5
    timer = json.loads(result.stdout)
    assert timer["type"] == "type-safe-monitor-timer"
    assert timer["reason"] == "idle"
    assert timer["jev_decisions"] == 1
    assert timer["last_wake_probability"] == 0.1
    assert timer["evidence"][0]["path"] == str(job_log.resolve())
    assert len(server.requests) == 1
    kinds = [json.loads(line)["kind"] for line in decision_log.read_text().splitlines()]
    assert kinds == ["jev_decision", "timer_wake"]


def test_idle_wake_fires_when_watched_file_never_appears(tmp_path: Path) -> None:
    with DecisionServer([]) as server:
        result = run_cli([
            "--log", str(tmp_path / "never-created.log"),
            "--task", "Train the model.",
            "--poll-seconds", "0.05",
            "--idle-wake", "0.3",
        ], server.endpoint)

    assert result.returncode == 4, result.stderr
    assert json.loads(result.stdout)["reason"] == "idle"
    assert server.requests == []


def test_idle_timer_resets_while_evidence_keeps_changing(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    job_log.write_text("step 0\n")
    writing = True

    def writer() -> None:
        step = 1
        while writing:
            time.sleep(0.1)
            with job_log.open("a") as handle:
                handle.write(f"step {step}\n")
            step += 1

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        with DecisionServer([0.1] * 200) as server:
            result = run_cli([
                "--log", str(job_log),
                "--task", "Train the model.",
                "--poll-seconds", "0.05",
                "--settle-seconds", "0.05",
                "--idle-wake", "0.5",
                "--max-wait", "1.5",
            ], server.endpoint)
    finally:
        writing = False
        thread.join()

    assert result.returncode == 4, result.stderr
    assert json.loads(result.stdout)["reason"] == "max-wait"


def test_max_wait_applies_to_probe_mode(tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    status.write_text('{"status":"running"}\n')

    with DecisionServer([0.1]) as server:
        result = run_cli([
            "--probe-command", shlex.join(["/bin/cat", str(status)]),
            "--probe-seconds", "0.05",
            "--task", "Wait for completion.",
            "--max-wait", "0.4",
        ], server.endpoint)

    assert result.returncode == 4, result.stderr
    timer = json.loads(result.stdout)
    assert timer["reason"] == "max-wait"
    assert timer["evidence"][0]["returncode"] == 0
    assert "stdout" not in timer["evidence"][0]


def test_idle_wake_applies_to_a_silent_stream(tmp_path: Path) -> None:
    emitter = tmp_path / "silent.py"
    emitter.write_text(
        "import time\n"
        "print('healthy', flush=True)\n"
        "time.sleep(30)\n"
    )

    with DecisionServer([0.1]) as server:
        result = run_cli([
            "--stream-command", shlex.join([sys.executable, str(emitter)]),
            "--task", "Watch the worker.",
            "--poll-seconds", "0.05",
            "--settle-seconds", "0.05",
            "--idle-wake", "0.5",
        ], server.endpoint)

    assert result.returncode == 4, result.stderr
    timer = json.loads(result.stdout)
    assert timer["reason"] == "idle"
    assert timer["evidence"][0]["stream_open"] is True


def test_non_finite_durations_are_rejected() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "type_safe_monitor_cli.cli", "wait", "--stdin", "--task", "x", "--idle-wake", "nan"],
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 2
    assert "finite" in result.stderr


def test_mirrored_append_that_replaces_the_file_is_reported_as_append(tmp_path: Path) -> None:
    path = tmp_path / "run.log"
    path.write_text("step 1: healthy\n" * 50)
    before = take_snapshots([path], 100_000)
    mirror = tmp_path / ".run.log.rsync-tmp"
    mirror.write_text("step 1: healthy\n" * 50 + "fatal: CUDA out of memory\n")
    os.replace(mirror, path)  # what rsync -a does when the source file grew
    after = take_snapshots([path], 100_000)

    changes = changed_evidence(before, after, 100_000)

    assert changes[0]["change"] == "appended"
    assert changes[0]["text"] == "fatal: CUDA out of memory\n"


def test_metadata_only_changes_do_not_call_jev(tmp_path: Path) -> None:
    job_log = tmp_path / "job.log"
    job_log.write_text("step 1: healthy\n")

    with DecisionServer([0.1, 0.9]) as server:
        env = fixture_environment()
        env["OPENROUTER_API_KEY"] = "test-key"
        process = subprocess.Popen(
            [
                sys.executable, "-m", "type_safe_monitor_cli.cli", "wait",
                "--log", str(job_log),
                "--task", "Train the model.",
                "--endpoint", server.endpoint,
                "--poll-seconds", "0.05",
                "--settle-seconds", "0.05",
                "--quiet",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            wait_for_requests(server, 1)
            for _ in range(3):
                os.utime(job_log, None)
                copy = tmp_path / "identical-copy"
                copy.write_bytes(job_log.read_bytes())
                os.replace(copy, job_log)
                time.sleep(0.15)
            assert len(server.requests) == 1
            with job_log.open("a") as handle:
                handle.write("fatal: worker exited\n")
            stdout, stderr = process.communicate(timeout=5)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    assert process.returncode == 0, stderr
    change = json.loads(stdout)["changed_evidence"][0]
    assert change["change"] == "appended"
    assert change["text"] == "fatal: worker exited\n"
    assert len(server.requests) == 2


def test_restarted_stream_repeating_its_previous_run_is_not_rejudged(tmp_path: Path) -> None:
    counter = tmp_path / "runs.txt"
    watcher = tmp_path / "watch.py"
    watcher.write_text(
        "import pathlib, sys\n"
        f"counter = pathlib.Path({str(counter)!r})\n"
        "runs = int(counter.read_text()) + 1 if counter.exists() else 1\n"
        "counter.write_text(str(runs))\n"
        "print('{\"status\": \"failed\", \"error\": \"worker exited\"}' if runs >= 6 else '{\"status\": \"running\", \"step\": 10}', flush=True)\n"
    )

    with DecisionServer([0.1, 0.9]) as server:
        result = run_cli([
            "--stream-command", shlex.join([sys.executable, str(watcher)]),
            "--restart-stream",
            "--restart-seconds", "0.05",
            "--poll-seconds", "0.02",
            "--settle-seconds", "0.5",  # each run's output and its end record form one batch
            "--task", "Watch the worker.",
        ], server.endpoint)

    assert result.returncode == 0, result.stderr
    assert int(counter.read_text()) == 6
    assert len(server.requests) == 2
    assert "worker exited" in json.loads(result.stdout)["changed_evidence"][0]["text"]


def test_identical_restarted_stream_counts_as_idle(tmp_path: Path) -> None:
    command = shlex.join([sys.executable, "-c", "print('{\"status\": \"running\", \"step\": 10}')"])

    with DecisionServer([0.1]) as server:
        result = run_cli([
            "--stream-command", command,
            "--restart-stream",
            "--restart-seconds", "0.05",
            "--poll-seconds", "0.02",
            "--settle-seconds", "0.5",  # each run's output and its end record form one batch
            "--idle-wake", "1.5",
            "--task", "Watch the worker.",
        ], server.endpoint)

    assert result.returncode == 4, result.stderr
    assert json.loads(result.stdout)["reason"] == "idle"
    assert len(server.requests) == 1


def test_observer_commands_do_not_receive_the_jev_key(tmp_path: Path) -> None:
    command = "printenv OPENROUTER_API_KEY || echo key-absent"

    with DecisionServer([0.9]) as server:
        result = run_cli([
            "--probe-command", command,
            "--task", "Check the job.",
        ], server.endpoint, env_extra={"OPENROUTER_API_KEY": "offline-test-marker"})

    assert result.returncode == 0, result.stderr
    assert "offline-test-marker" not in result.stdout
    assert "key-absent" in result.stdout
    assert "offline-test-marker" not in json.dumps(server.requests)


def test_repeated_sigterm_exits_130_and_stops_the_stream_command(tmp_path: Path) -> None:
    import signal

    watcher = tmp_path / "watch.py"
    watcher.write_text(
        "import os, sys, time\n"
        "open(sys.argv[1], 'w').write(str(os.getpid()))\n"
        "print('healthy', flush=True)\n"
        "time.sleep(60)\n"
    )
    for trial in range(5):
        pid_file = tmp_path / f"watcher-{trial}.pid"
        with DecisionServer([0.1]) as server:
            env = fixture_environment()
            env["OPENROUTER_API_KEY"] = "test-key"
            process = subprocess.Popen(
                [
                    sys.executable, "-m", "type_safe_monitor_cli.cli", "wait",
                    "--stream-command", shlex.join([sys.executable, str(watcher), str(pid_file)]),
                    "--task", "Watch the worker.",
                    "--endpoint", server.endpoint,
                    "--settle-seconds", "0.05",
                    "--quiet",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            try:
                wait_for_requests(server, 1)
                time.sleep(0.05 * trial)
                process.send_signal(signal.SIGTERM)  # A supervisor can send the signal twice.
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=5)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

        assert process.returncode == 130, stderr
        assert stderr == ""
        watcher_pid = int(pid_file.read_text())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(watcher_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            raise AssertionError(f"stream command {watcher_pid} survived the monitor")

def test_refuse_to_send_the_configured_key_in_evidence(tmp_path: Path) -> None:
    log = tmp_path / "job.log"
    log.write_text("synthetic output containing offline-test-marker")
    with DecisionServer([0.8]) as server:
        result = run_cli([
            "--log", str(log), "--task", "Wait for completion.",
            "--poll-seconds", "0.02", "--settle-seconds", "0.02",
        ], server.endpoint, env_extra={"OPENROUTER_API_KEY": "offline-test-marker"})
    assert result.returncode == 2
    assert "Refusing to send" in result.stderr
    assert "offline-test-marker" not in result.stderr + result.stdout
    assert not server.requests


def test_reject_custom_endpoint_before_sending(tmp_path: Path) -> None:
    log = tmp_path / "job.log"
    log.write_text("progress")
    with DecisionServer([0.8]) as server:
        result = run_cli([
            "--log", str(log), "--task", "Wait for completion.",
            "--poll-seconds", "0.02", "--settle-seconds", "0.02",
        ], server.endpoint + "/other")
    assert result.returncode == 2
    assert "Unsupported decision endpoint" in result.stderr
    assert not server.requests


def test_append_excludes_writes_after_the_snapshot(tmp_path: Path) -> None:
    log = tmp_path / "progress.log"
    log.write_text("first batch\n")
    before = take_snapshots([log], 100)
    with log.open("a") as stream:
        stream.write("second batch\n")
    current = take_snapshots([log], 100)
    with log.open("a") as stream:
        stream.write("later batch\n")
    change = changed_evidence(before, current, 100)[0]
    assert change["text"] == "second batch\n"
    assert change["appended_bytes"] == len(change["text"].encode())


def test_directory_as_log_fails_without_a_traceback(tmp_path: Path) -> None:
    with DecisionServer([0.8]) as server:
        result = run_cli(["--log", str(tmp_path), "--task", "Check progress."], server.endpoint)
    assert result.returncode == 2
    assert "I/O error" in result.stderr
    assert "Traceback" not in result.stderr
    assert str(tmp_path) not in result.stderr
    assert not server.requests
