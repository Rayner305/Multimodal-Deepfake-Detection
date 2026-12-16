"""Resume the local paired LAV-DF evaluation with fixed or scheduled preparation workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from datetime import datetime
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/lavdf-full"


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError("Network access disabled for the local evaluation")


def set_mode(workers):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    priority = 0x4000 if workers == 1 else 0x20  # BELOW_NORMAL or NORMAL
    if not kernel.SetPriorityClass(ctypes.c_void_p(-1), priority):
        raise ctypes.WinError(ctypes.get_last_error())
    print(f"{datetime.now().astimezone().isoformat()} active preparation workers: {workers}",
          flush=True)


class ScheduledPool:
    """Keep the evaluator's bounded submission queue and ordered result collection."""

    def __init__(self, switch_at, max_workers, change=set_mode, now=time.time, *, initial_workers=1):
        self.switch_at = switch_at
        self.max_workers = max_workers
        self.initial_workers = initial_workers
        self.change = change
        self.now = now
        self.pool = None
        self.heavy = False

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=self.initial_workers)
        return self

    def submit(self, fn, *args, **kwargs):
        if not self.heavy and self.now() >= self.switch_at:
            # Finish the bounded set of already submitted clips before adding workers.
            self.pool.shutdown(wait=True)
            self.change(self.max_workers)
            self.pool = ThreadPoolExecutor(max_workers=self.max_workers)
            self.heavy = True
        return self.pool.submit(fn, *args, **kwargs)

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)


@contextmanager
def exclusive_run():
    import msvcrt
    with (OUTPUT / "worker.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--switch-at", type=datetime.fromisoformat)
    mode.add_argument("--workers", type=int, choices=range(1, 15), help="Fixed worker count, no timed switch")
    parser.add_argument("--initial-workers", type=int, choices=(1, 2, 3, 4))
    options = parser.parse_args()
    target = options.switch_at
    if target is not None and target.tzinfo is None:
        parser.error("Specify the UTC offset with the switch time")
    if target is None and options.initial_workers is not None:
        parser.error("--initial-workers requires --switch-at")
    os.chdir(ROOT)
    sys.addaudithook(offline)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      PIP_NO_INDEX="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled")
    if not (OUTPUT / "configuration.json").is_file():
        raise FileNotFoundError("Missing existing full evaluation configuration")
    if target is None:
        print(f"Offline evaluation, fixed at {options.workers} workers", flush=True)
    else:
        print(f"Offline evaluation, switch to four workers at {target.isoformat()}", flush=True)
    set_mode(options.workers or options.initial_workers or 1)
    import run_lavdf_gpu as runner
    # Only preparation concurrency changes. All model, provenance and scoring logic
    # stays in the original runner, which skips each saved clip.
    if target is not None:
        runner.ThreadPoolExecutor = lambda max_workers: ScheduledPool(
            target.timestamp(), max_workers, initial_workers=options.initial_workers or 1)
    args = argparse.Namespace(output=OUTPUT, small_batch=False, workers=options.workers or 4,
                              training_run=ROOT / "model")
    with exclusive_run():
        progress = OUTPUT / "progress.json"
        try:
            runner.run(args)
        except BaseException as error:
            previous = runner.read_json(progress) if progress.exists() else {}
            runner.write_json(progress, {**previous, "phase": "stopped", "error": str(error)})
            raise


if __name__ == "__main__":
    main()
