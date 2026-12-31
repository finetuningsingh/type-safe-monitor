# TypeSafe Monitor

Let a long-running job keep working until it needs your attention. This command-line tool watches files, a stream or a repeating status check. It batches changes and asks Jev through OpenRouter whether an agent should resume. On wake, the command returns JSON with the changed evidence. Your caller decides what to do next.

**Live mode sends the task, context and recent job output to OpenRouter and may incur charges.** Use only data you can share with the service. Try the offline example first.

## Try it offline

From the repository root on macOS or Linux, use Python 3.11 or later.

```sh
python3 examples/demo.py
```

The demo writes two synthetic progress messages to a temporary file. It replaces the network call with scripted probabilities. The first decision (0.12) keeps the watcher waiting. The second (0.91) returns the new line and exits with code 0. You can run this without installing the package or setting a key.

## Install

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
type-safe-monitor wait --help
```

With uv, `uv tool install .` also works. Both `type-safe-monitor` and `typesafe-monitor` run the same CLI. The installed package uses only the Python standard library.

## Watch a job

Provide `OPENROUTER_API_KEY` through your environment or a secret manager. Use a dedicated, sanitized progress log. For example, start this command in one terminal.

```sh
type-safe-monitor wait \
  --log progress.log \
  --task "Review the results when the export finishes or fails." \
  --context "An export is running. Routine progress needs no action." \
  --idle-wake 120 --max-wait 1800
```

In a second terminal in the same directory, append a status line to the example log.

```sh
printf '%s\n' 'Export finished. Results ready for review.' >> progress.log
```

Live decisions can vary. By default, the command wakes at a probability of 0.5 or higher. Use `--threshold` to change it. An idle or maximum wait timer can return control even when the model never asks to wake. Timers are checked between operations, so an in-flight probe, request or retry can delay them.

### Pick one source

| Option | What it reads |
| --- | --- |
| `--log FILE` | Recent text and changes. Repeat the option to watch several files. |
| `--stdin` | Text or JSON lines from a pipe, including the end of the stream. |
| `--probe-command COMMAND` | A trusted shell command run periodically. Checks exit status and changes in stdout and stderr. |
| `--stream-command COMMAND` | A trusted command producing a continuous stream. Use `--restart-stream` to start it again on exit. |

Command modes execute the supplied string in a shell with your permissions. Use a fixed, read-only observer. Never construct a command from job output. The watcher removes `OPENROUTER_API_KEY` from the child environment, but the child can access other environment variables and local files. Shell startup scripts can also reload secrets. Treat returned evidence as untrusted text.

### What leaves the machine

- The [OpenRouter Decisions API](https://openrouter.ai/docs/guides/features/decisions) receives the full task and context, evidence type, recent text, changes and relevant status information. This includes text supplied via `--task-file` or `--context-file`. The default model is `typesafe/jev-1.13`. Use `JEV_MODEL` to set a different default or `--model` for one invocation. Each new decision resends recent text. Retries can also incur charges.
- The default limits are 200,000 recent bytes per file, stream or probe channel and 50,000 bytes per change excerpt. Adjust `--tail-bytes` and `--change-bytes` to fit the job. These limits do not bound the entire request.
- The watcher replaces file path fields with labels such as `log-1` for the API request. It sends command output, including stderr, which can contain paths or secrets. **There is no general redaction of input text.** Filter sensitive content before the watcher sees it.
- Local JSON results may contain actual file paths and excerpts. The optional `--decision-log FILE` writes local decision metadata, including file paths, usage, timing and errors. Keep those files and captured output private.

### Handle the result

| Exit | Meaning |
| --- | --- |
| 0 | The wake threshold was met. Read `changed_evidence` from stdout. |
| 2 | Check the arguments, key, file access or decision service. Transient service errors are retried up to the configured attempt count. |
| 3 | The stream ended and the model declined to wake. |
| 4 | A timer expired. Check `reason` in stdout for `idle` or `max-wait`. |
| 130 | The watcher was interrupted. |

Use `--settle-seconds` to group nearby writes and `--max-batch-seconds` to avoid waiting for a busy log to go quiet. The monitor can miss information outside the retained text. Verify job completion and failures independently.

## Test

```sh
python -m pip install pytest
python -m pytest -q
```

The tests use synthetic inputs and a local HTTP fixture. They require no live credentials. Run them from the installed environment above.

## License

[MIT](LICENSE)
