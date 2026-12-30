"""Work through many images, with a log from which an interrupted run goes on."""

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .errors import GpuError, SkydiffError


def read(log):
    """The last line that a log has for each task, by the task's name."""
    lines = {}
    path = Path(log)
    for text in path.read_text().splitlines() if path.exists() else ():
        try:
            line = json.loads(text)
            lines[line["task"]] = line
        except (ValueError, KeyError, TypeError):
            # The run was stopped while it wrote this line.
            continue
    return lines


def run(function, tasks, log, *, workers=1):
    """Call ``function(task)`` for every task that ``log`` does not settle yet.

    A task is a name, such as that of an image. Each call adds a line of JSON to the
    log: the ``task``, the ``seconds`` it took, and either the ``result`` that the
    function returned or the type of its ``error`` with a ``message``. A result that
    JSON cannot hold is an error.

    An ``SkydiffError``, which ``function`` can also raise for a difference that it turns
    down, settles its task, because the same images would fail again. A task whose
    error has another cause, such as a ``GpuError`` or a missing file, is tried again
    by the next run. ``workers`` threads can share a GPU.

    Returns how many tasks ended in each way during this run: ``"done"``, or the type
    of an error.
    """
    log = Path(log)
    settled = {name for name, line in read(log).items() if not line.get("again")}
    waiting = [task for task in dict.fromkeys(tasks) if task not in settled]
    counts = Counter()

    def attempt(task):
        line, start = {"task": task}, time.monotonic()
        try:
            line["result"] = function(task)
            json.dumps(line["result"])
        except Exception as error:  # noqa: BLE001
            line.pop("result", None)
            line.update(error=type(error).__name__, message=str(error))
            line["again"] = not isinstance(error, SkydiffError) or isinstance(error, GpuError)
        line["seconds"] = round(time.monotonic() - start, 3)
        return line

    text = log.read_bytes() if log.exists() else b""
    with log.open("a") as file, ThreadPoolExecutor(workers) as pool:
        if text and not text.endswith(b"\n"):
            file.write("\n")
        calls = [pool.submit(attempt, task) for task in waiting]
        try:
            for call in as_completed(calls):
                line = call.result()
                file.write(json.dumps(line) + "\n")
                file.flush()
                counts[line.get("error", "done")] += 1
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return dict(counts)
