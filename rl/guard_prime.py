"""Run from an always-on host. No launch unless --launch is explicitly supplied."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

CONFIG = Path(__file__).with_name("prime-fidelity.toml").resolve()
TERMINAL = {"STOPPED", "PAUSED", "FAILED", "COMPLETED", "CANCELED", "CANCELLED"}
FAILURES = r"Trace failed|HarnessError|MCPError|ToolsetError|SandboxError|evaluation/render|evaluation/judge|Payment required|No admitted train payload|Train batch|SUCCESS Step"
FATAL = r"Payment required|insufficient (funds|credits)|evaluation/(render|judge)|OutOfMemoryError|CUDA out of memory|Grad\. Norm (nan|inf)|Traceback \(most recent call last\)"
interrupted = False


def cli(*args, timeout=20):
    result = subprocess.run(["uvx", "--from", "prime==0.34.1", "prime", "--plain", *args], text=True, capture_output=True,
                            timeout=timeout, check=True,
                            env={**os.environ, "PRIME_TRACES_OPT_OUT": "true"})
    return result.stdout


def state(run):
    return json.loads(cli("train", "get", run, "--restarts", "-o", "json"))["run"]


def balance():
    value = float(json.loads(cli("wallet", "-o", "json"))["balance_usd"])
    if not math.isfinite(value):
        raise ValueError("invalid balance")
    return value


def detect(logs, trainer, episodes):
    if re.search(r"MCPError: Not Found|ToolsetError: tool server 'mc' not serving", logs):
        return "unexpected MCP route or tool server failure"
    if re.search(FATAL, logs + "\n" + trainer, re.I):
        return "billing, scoring or trainer failure"
    # Count each trace once, even when the CLI prints its traceback over many lines.
    failures = {line for line in logs.splitlines() if "Trace failed in group" in line}
    if len(failures) >= 3 or "No admitted train payload" in logs:
        return "repeated environment failures or no usable training data"
    rows = list(dict.fromkeys(line for line in episodes.splitlines() if "Finished rollout in" in line))
    if len(rows) >= 24 and all("reward=0.000 " in line for line in rows[-24:]):
        return "24 consecutive zero rewards"
    if len(rows) >= 40 and all("spawn_valid=0 " in line for line in rows[-40:]):
        return "40 consecutive invalid spawns"


class StopUnconfirmed(RuntimeError):
    pass


def stop(run, log, wait=time.sleep):
    # A successful stop request is not confirmation that billing ended.
    for attempt in range(12):
        try:
            status = state(run)["status"]
            if status in TERMINAL:
                log(status)
                return status
            if status == "PAUSING":
                log("URGENT: PAUSING can still bill. Escalate to Prime immediately.")
        except Exception as e:
            log("Status unavailable: " + type(e).__name__)
        if attempt % 3 == 0:
            try:
                cli("train", "stop", run, "--yes")
            except Exception as e:
                log("Stop unconfirmed: " + type(e).__name__)
        wait(10)
    raise StopUnconfirmed(f"URGENT: no terminal confirmation for {run}. Contact Prime support now.")


def watch(run, deadline, reserve, log):
    last_ok = progress_at = time.time()
    progress = (0, 0)
    reason = "monitor interrupted"
    while not interrupted:
        now = time.time()
        if now >= deadline or now - last_ok > 100:
            reason = "deadline or monitoring gap"
            break
        try:
            info = state(run)
            status = info["status"]
            if status in TERMINAL:
                log(status)
                return status
            if status == "PAUSING" or (info.get("restarts") or {}).get("count", 0):
                reason = "pause pending or unexpected restart"
                break
            funds = balance()
            if funds <= reserve:
                reason = "wallet reserve reached"
                break
            if status == "RUNNING":
                def fetch(flags):
                    return cli("train", "logs", run, "--since", "1h" if "--env" in flags else "10m", "--tail", "150", *flags)
                with concurrent.futures.ThreadPoolExecutor(3) as pool:
                    logs, trainer, episodes = pool.map(fetch, [
                        ["--regex", "--search", FAILURES],
                        ["-c", "trainer", "--regex", "--search", "SUCCESS|Traceback|OutOfMemoryError|CUDA out of memory|Grad. Norm"],
                        ["--env", "mine-reconstruct-training-pilot", "--search", "Finished rollout"],
                    ])
                problem = detect(logs, trainer, episodes)
                if problem:
                    reason = problem
                    break
                for step, count in re.findall(r"Step (\d+) collecting.*?Train batch (\d+)/", logs):
                    if (int(step), int(count)) > progress:
                        progress = (int(step), int(count))
                        progress_at = now
                if now - progress_at >= 900:
                    reason = "15 minutes without admitted batch progress"
                    break
            if time.time() - now > 100:
                reason = "monitoring interrupted during poll"
                break
            log(f"{status} wallet={funds:.4f} progress={progress}")
            last_ok = now
        except (ValueError, KeyError, subprocess.SubprocessError) as e:
            log("Telemetry unavailable: " + type(e).__name__)
        time.sleep(15)
    log("Stopping: " + reason)
    return stop(run, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--attach", metavar="RUN_ID")
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--reserve-usd", type=float, required=True)
    args = parser.parse_args()
    if args.minutes < 1 or not (0 < args.reserve_usd < math.inf):
        parser.error("Specify a positive runtime and wallet reserve")
    def interrupt(*_):
        global interrupted
        interrupted = True
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    deadline = time.time() + 60 * args.minutes
    run = args.attach
    if args.launch:
        cfg = json.loads(cli("train", "validate", str(CONFIG), "-o", "json", timeout=90))
        orch = cfg["components"]["orchestrator"]
        sources = orch["train"]["source"]
        if (len(sources) != 1 or sources[0]["env"]["taskset"]["split"] != "train"
                or sources[0]["env"]["agent"]["runtime"]["type"] != "subprocess"
                or orch["max_steps"] > 2 or not 1 <= orch["concurrency"]["max_inflight"] <= 8):
            raise SystemExit("Unexpected training split, harness runtime or limits. No launch.")
        # Historical GPU estimate only. Sandboxes, inference, price changes and
        # delayed billing require additional headroom in the caller's reserve.
        if (balance() <= args.reserve_usd + 14.37 * args.minutes / 60
                or interrupted or time.time() >= deadline):
            raise SystemExit("Preflight failed. No launch.")
        # Never retry an ambiguous submission.
        try:
            result = json.loads(cli("train", str(CONFIG), "--gpu-type", "H100_80GB",
                                    "--yes", "-o", "json", timeout=90))["run"]
            run = result.get("runId") or result["id"]
        except Exception as exc:
            raise SystemExit("Launch unconfirmed. Check Prime and attach by ID before retrying.") from exc
    if not re.fullmatch("[A-Za-z0-9_-]+", run):
        parser.error("Invalid run ID")
    path = CONFIG.parent / "outputs" / f"{run}.log"
    def log(msg):
        line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + msg
        try:
            print(line, flush=True)
        except OSError:
            pass
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as f:
                print(line, file=f)
        except OSError:
            pass
    log(f"run={run} deadline={deadline} reserve={args.reserve_usd}")
    try:
        final = watch(run, deadline, args.reserve_usd, log)
    except StopUnconfirmed:
        raise
    except Exception as exc:
        log("Monitor exception: " + type(exc).__name__)
        stop(run, log)
        raise
    if final != "COMPLETED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
