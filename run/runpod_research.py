#!/usr/bin/env python3
"""Run one bounded research job on a RunPod GPU, then terminate the Pod."""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
MAX_RATE = 0.50
MAX_SECONDS = 100 * 60  # $0.833 compute at the maximum rate; reserve for storage/cleanup.
POLL = 2
GPU_RANK = ("H200", "H100", "B200", "RTX 5090", "A100", "RTX 4090", "RTX 6000 Ada", "L40S", "L40", "RTX 3090", "A6000", "A5000", "A40")


def cli(*args, timeout=60):
    result = subprocess.run(["runpodctl", *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        print(f"RunPod CLI: {result.stderr.strip() or result.stdout.strip() or 'No error details'}", flush=True)
        result.check_returncode()
    return json.loads(result.stdout)


def create_expiry_args(allow_local_expiry):
    help_text = subprocess.check_output(["runpodctl", "pod", "create", "--help"], text=True)
    if "--terminate-after" in help_text:
        return ["--terminate-after", "100m"]
    if not allow_local_expiry:
        raise RuntimeError("Installed runpodctl does not support --terminate-after. "
                           "Use --allow-local-expiry to rely on local cleanup (keep the computer online).")
    print("WARNING: server-side expiry is unavailable; local deadline and cleanup only.", flush=True)
    return []


def is_capacity_error(exc):
    if not isinstance(exc, subprocess.CalledProcessError):
        return False
    message = ((exc.stderr or "") + " " + (exc.stdout or "")).lower()
    return any(phrase in message for phrase in (
        "no available gpu", "no available machine", "no instances available", "no capacity",
        "no longer any instances available", "out of stock", "insufficient capacity", "no suitable machine", "not enough gpus",
        "gpu is unavailable", "gpu unavailable", "gpu type is not available",
    ))


def api(path, method="GET"):
    req = urllib.request.Request("https://api.runpod.io/v2/" + path, method=method,
                                 headers={"Authorization": "Bearer " + os.environ["RUNPOD_API_KEY"]})
    with urllib.request.urlopen(req, timeout=20) as response:
        body = response.read()
        return json.loads(body) if body else None


def candidates(gpus):
    choices = []
    for gpu in gpus:
        price = gpu.get("securePricePerHr")
        if not gpu.get("available") or not gpu.get("secureCloud") or price is None:
            continue
        if not 0 < price <= MAX_RATE or gpu.get("memoryInGb", 0) < 16:
            continue
        name = gpu["gpuId"]
        rank = next((i for i, model in enumerate(GPU_RANK) if model in name), len(GPU_RANK))
        choices.append((rank, -gpu["memoryInGb"], price, name))
    return sorted(choices)


def remaining(deadline):
    seconds = int(deadline - time.monotonic())
    if seconds <= 0:
        raise TimeoutError("Local budget deadline reached")
    return seconds


def clone_command(repo, branch, target=None):
    # Read-only GitHub token, if supplied, is used only by Git's credential helper.
    helper = '!f() { if [ "$1" = get ]; then printf "username=x-access-token\\npassword=%s\\n" "$GITHUB_TOKEN"; fi; }; f'
    git = ["git", "-c", "credential.helper=", "-c", f"credential.helper={helper}"]
    if target is None:
        return [*git, "ls-remote", "--exit-code", "--heads", repo, "refs/heads/" + branch]
    return [*git, "clone", "--depth", "1", "--branch", branch, repo, target]


def ssh_args(connection, known_hosts):
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known_hosts}",
            "-p", str(connection["port"]), f"{connection['username']}@{connection['host']}"]


def wait_for_ssh(pod_id, deadline, known_hosts):
    while remaining(deadline) > 20:
        pod = api(f"pods/{pod_id}")
        if not 0 < float(pod["cost"]) <= MAX_RATE:
            raise RuntimeError(f"Unexpected hourly compute rate: {pod['cost']}")
        connection = pod.get("ssh", {}).get("direct")
        if connection and pod["status"] == "RUNNING":
            args = ssh_args(connection, known_hosts)
            probe = subprocess.run([*args, "true"], capture_output=True, timeout=15)
            if probe.returncode == 0:
                return args
        time.sleep(10)
    raise TimeoutError("Pod did not become reachable")


def terminate(pod_id):
    for attempt in range(4):
        try:
            api(f"pods/{pod_id}", "DELETE")
            print(f"Terminated Pod {pod_id}", flush=True)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return
            print(f"Termination attempt {attempt + 1}: HTTP {exc.code}", flush=True)
        except Exception as exc:
            print(f"Termination attempt {attempt + 1}: {type(exc).__name__}", flush=True)
        time.sleep(5)
    raise RuntimeError(f"Could not confirm termination of {pod_id}; terminate it in the RunPod console immediately.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="https://github.com/neskhodovskiy/cv-dt-01.git")
    parser.add_argument("--branch", default="develop")
    parser.add_argument("--limit", type=int, default=None, help="Override LIMIT in the notebook")
    parser.add_argument("--wait-minutes", type=int, default=0, help="0 waits indefinitely without renting a Pod")
    parser.add_argument("--dry-run", action="store_true", help="List eligible GPUs, never create a Pod")
    parser.add_argument("--allow-local-expiry", action="store_true", help="Allow CLI without server-side automatic termination; keep this host running")
    args = parser.parse_args()
    if not os.environ.get("RUNPOD_API_KEY"):
        parser.error("Set RUNPOD_API_KEY in the environment")
    if args.limit is not None and not 1 <= args.limit <= 100:
        parser.error("--limit must be between 1 and 100")
    if not args.repo.startswith("https://github.com/") or "@" in args.repo:
        parser.error("Use a GitHub HTTPS clone URL without embedded credentials")
    name = "cv-research-" + uuid.uuid4().hex[:12]
    output = ROOT / "run" / "artifacts" / name
    deadline_wait = time.monotonic() + args.wait_minutes * 60 if args.wait_minutes else float("inf")
    pod_id = None
    try:
        if not args.dry_run:
            expiry_args = create_expiry_args(args.allow_local_expiry)
            # Fail before billing if the branch cannot be cloned with the supplied access.
            git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
            subprocess.run(clone_command(args.repo, args.branch), env=git_env,
                           stdout=subprocess.DEVNULL, check=True, timeout=30)
        while True:
            options = candidates(cli("gpu", "list"))
            print("Eligible GPUs:", [(x[3], x[2]) for x in options], flush=True)
            if args.dry_run:
                return
            for _, _, price, gpu_id in options:
                print(f"Creating {gpu_id} at quoted ${price:.2f}/h; max rental 100 minutes", flush=True)
                deadline = time.monotonic() + MAX_SECONDS
                # One create attempt only: an ambiguous response can mean a billable Pod was created.
                try:
                    created = cli("pod", "create", "--name", name, "--image", IMAGE,
                                  "--gpu-id", gpu_id, "--gpu-count", "1", "--cloud-type", "SECURE",
                                  "--container-disk-in-gb", "40", "--volume-in-gb", "0",
                                  "--ports", "22/tcp", "--min-cuda-version", "12.9",
                                  *expiry_args, timeout=90)
                    pod_id = created["id"]
                except Exception as exc:
                    # Reconcile by unique name; never issue a second create after uncertain outcome.
                    matches = [p for p in api("pods")["pods"] if p["name"] == name]
                    if len(matches) == 1:
                        pod_id = matches[0]["id"]
                    if not matches and is_capacity_error(exc):
                        print(f"{gpu_id} is no longer available; trying next GPU.", flush=True)
                        continue
                    if not pod_id:
                        print(f"Creation status uncertain or request rejected. Check RunPod for {name}; no retry was issued.", flush=True)
                    raise
                break
            if pod_id:
                break
            if time.monotonic() >= deadline_wait:
                raise TimeoutError("No eligible GPU became available")
            print(f"No eligible GPU could be allocated. Retrying in {POLL}s.", flush=True)
            time.sleep(POLL)

        output.mkdir(parents=True, exist_ok=False)
        print(f"Pod ID: {pod_id}; output: {output}", flush=True)
        (output / "pod_id.txt").write_text(pod_id)
        ssh = wait_for_ssh(pod_id, deadline, output / "known_hosts")
        # Clone on the Pod. No host SSH agent or reusable GitHub credential is forwarded.
        token = os.environ.get("GITHUB_TOKEN", "")
        clone = "mkdir -p /workspace && " + shlex.join(clone_command(args.repo, args.branch, "/workspace/research"))
        # The token is passed over encrypted SSH stdin, never in argv or a Git URL.
        clone = 'IFS= read -r GITHUB_TOKEN; export GITHUB_TOKEN GIT_TERMINAL_PROMPT=0; ' + clone
        subprocess.run([*ssh, clone], input=token + "\n", text=True, check=True, timeout=remaining(deadline))
        remote = (ROOT / "run" / "worker.sh").read_text()
        worker = (ROOT / "run" / "execute_notebook.py").read_text()
        setup = "cd /workspace/research && mkdir -p run && " + "cat > run/execute_notebook.py"
        subprocess.run([*ssh, setup], input=worker, text=True, check=True, timeout=remaining(deadline))
        limit = str(args.limit) if args.limit is not None else ""
        command = "cd /workspace/research && bash -s -- " + shlex.quote(limit)
        try:
            subprocess.run([*ssh, command], input=remote, text=True, check=True,
                           timeout=max(1, remaining(deadline) - 120))
        finally:
            # Retrieve any completed or partial output before deleting ephemeral storage.
            for file in ("results.json", "results_report.html", "executed.ipynb", "run.log"):
                try:
                    with (output / file).open("wb") as sink:
                        subprocess.run([*ssh, "cat /workspace/research/" + file], stdout=sink,
                                       check=True, timeout=min(30, remaining(deadline)))
                except Exception:
                    print(f"Could not retrieve {file}", flush=True)
        if not all((output / f).is_file() and (output / f).stat().st_size for f in ("results.json", "results_report.html", "executed.ipynb")):
            raise RuntimeError("Run completed without all required artifacts")
        print(f"Results saved in {output}", flush=True)
    finally:
        if pod_id:
            terminate(pod_id)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
