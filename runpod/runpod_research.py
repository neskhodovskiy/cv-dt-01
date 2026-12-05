#!/usr/bin/env python3
"""Run one bounded research job on a RunPod GPU, then terminate the Pod."""
import argparse
import json
import logging
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[1]
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
MAX_RATE = 0.50
MAX_SECONDS = 4 * 60 * 60  # Default rental cap: up to $2 compute at MAX_RATE, excluding storage.
MAX_HOURS_LIMIT = 6  # --max-hours upper bound: up to $3 compute at MAX_RATE.
CLEANUP_SECONDS = 120
POLL = 2
SSH_STARTUP_SECONDS = 180
VOLUME_NAME = "cv-dt-01-cache"
VOLUME_SIZE_GB = 50
REMOTE_RESEARCH = "/tmp/research"
LOG = logging.getLogger("runpod_research")
# Approximate speed order, fastest first. Names match whole tokens of RunPod gpuId values,
# so "A40" does not match "RTX A4000" and "L40" does not match "L40S".
GPU_RANK = ("H200", "H100", "B200", "RTX 5090", "A100", "RTX 4090", "RTX 6000 Ada", "L40S", "L40", "RTX 3090",
            "A6000", "A5000", "A40", "RTX 4000 Ada", "A4500", "L4", "A4000", "RTX 2000 Ada")


def gpu_rank(name):
    """Position of a RunPod gpuId in GPU_RANK; unknown models rank last."""
    return next((i for i, model in enumerate(GPU_RANK)
                 if re.search(rf"(?<!\w){re.escape(model)}(?!\w)", name)), len(GPU_RANK))


def min_gpu_rank(model):
    """Rank limit for --min-gpu: the listed model or any faster one."""
    matches = [i for i, known in enumerate(GPU_RANK) if known.lower() == model.strip().lower()]
    if not matches:
        raise argparse.ArgumentTypeError(f"Unknown GPU model {model!r}; choose one of: {', '.join(GPU_RANK)}")
    return matches[0]


def cli(*args, timeout=60):
    result = subprocess.run(["runpodctl", *args], capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        print(f"RunPod CLI: {result.stderr.strip() or result.stdout.strip() or 'No error details'}", flush=True)
        result.check_returncode()
    return json.loads(result.stdout)


def create_expiry_args(allow_local_expiry):
    help_text = subprocess.check_output(["runpodctl", "pod", "create", "--help"], encoding="utf-8", errors="replace")
    if "--terminate-after" in help_text:
        return ["--terminate-after", f"{MAX_SECONDS // 60}m"]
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


def candidates(gpus, data_center=None, min_rank=None):
    """Affordable available GPUs, best first; with min_rank, only that rank or faster."""
    choices = []
    for gpu in gpus:
        price = gpu.get("securePricePerHr")
        if not gpu.get("available") or not gpu.get("secureCloud") or price is None:
            continue
        if not 0 < price <= MAX_RATE or gpu.get("memoryInGb", 0) < 16:
            continue
        if data_center and data_center not in available_centers(gpu):
            continue
        name = gpu["gpuId"]
        rank = gpu_rank(name)
        if min_rank is not None and rank > min_rank:
            continue
        choices.append((rank, -gpu["memoryInGb"], price, name))
    return sorted(choices)


def available_centers(gpu):
    return {entry["dataCenterId"] for entry in gpu.get("dataCenterAvailability", [])
            if entry.get("stockStatus", "").lower() in {"low", "medium", "high"}}


def find_volume(name):
    matches = []
    path = "network-volumes"
    while True:
        page = api(path)
        matches.extend(v for v in page["networkVolumes"] if v["name"] == name)
        cursor = page.get("pagination", {}).get("nextCursor")
        if not cursor:
            break
        path = "network-volumes?" + urllib.parse.urlencode({"cursor": cursor})
    if len(matches) > 1:
        raise RuntimeError(f"Multiple network volumes named {name!r}; choose a unique --volume-name")
    return matches[0] if matches else None


def preferred_center(gpus, options, min_rank=None):
    # Start with the highest-ranked affordable GPU, then prefer a center with
    # more eligible GPU models to improve future placement opportunities.
    by_id = {gpu["gpuId"]: gpu for gpu in gpus}
    for _, _, _, gpu_id in options:
        centers = available_centers(by_id[gpu_id])
        if centers:
            return min(centers, key=lambda dc: (-len(candidates(gpus, dc, min_rank)), dc))
    return None


def create_volume(name, size, data_center):
    LOG.info("Creating persistent volume %s (%s GB) in %s", name, size, data_center)
    # Do not retry an ambiguous creation: a persistent billable volume may exist.
    try:
        cli("network-volume", "create", "--name", name, "--size", str(size),
            "--data-center-id", data_center)
    except Exception:
        LOG.warning("Volume creation response failed; checking for an existing volume by name")
        found = find_volume(name)
        if found is None:
            raise
        return found
    found = find_volume(name)
    if found is None:
        raise RuntimeError(f"Volume {name!r} was not returned by the catalog; check RunPod before retrying")
    return found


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


def ssh_args(connection, known_hosts, identity_file=None):
    args = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known_hosts}",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]
    if identity_file:
        args += ["-i", str(identity_file), "-o", "IdentitiesOnly=yes"]
    return args + ["-p", str(connection["port"]), f"{connection['username']}@{connection['host']}"]


def wait_for_ssh(pod_id, deadline, known_hosts, startup_seconds=SSH_STARTUP_SECONDS, identity_file=None):
    startup_deadline = min(deadline, time.monotonic() + startup_seconds)
    attempt = 0
    LOG.info("Waiting for direct SSH on pod %s (startup timeout %ss)", pod_id, startup_seconds)
    while time.monotonic() < startup_deadline:
        attempt += 1
        pod = api(f"pods/{pod_id}")
        if not 0 < float(pod["cost"]) <= MAX_RATE:
            raise RuntimeError(f"Unexpected hourly compute rate: {pod['cost']}")
        ssh_info = pod.get("ssh") or {}
        connection = ssh_info.get("direct")
        LOG.info("SSH attempt %s: pod status=%s, rate=$%.3f/h, direct=%s, proxy=%s, time left=%ss",
                 attempt, pod.get("status"), float(pod["cost"]), bool(connection),
                 bool(ssh_info.get("proxy")), max(0, int(startup_deadline - time.monotonic())))
        if connection and pod["status"] == "RUNNING":
            args = ssh_args(connection, known_hosts, identity_file)
            LOG.info("Connecting to %s@%s:%s using %s", connection["username"], connection["host"],
                     connection["port"], str(identity_file) if identity_file else "default SSH identities/agent")
            try:
                probe = subprocess.run([args[0], "-v", *args[1:], "true"], capture_output=True,
                                       encoding="utf-8", errors="replace",
                                       timeout=max(1, min(15, int(startup_deadline - time.monotonic()))))
                if probe.returncode == 0:
                    LOG.info("SSH authenticated successfully; starting remote work")
                    return args
                LOG.warning("SSH failed (exit %s): %s", probe.returncode, probe.stderr.strip() or probe.stdout.strip() or "no diagnostics")
                if "permission denied" in probe.stderr.lower():
                    LOG.warning("Authentication rejected: check RunPod account SSH public key and local --ssh-key.")
            except subprocess.TimeoutExpired as exc:
                stderr = exc.stderr
                if isinstance(stderr, bytes):
                    stderr = stderr.decode("utf-8", errors="replace")
                LOG.warning("SSH probe timed out: %s", stderr or "no diagnostics")
        elif ssh_info.get("proxy") and not connection:
            LOG.warning("RunPod reports only proxy SSH; waiting for a public direct TCP/22 endpoint.")
        else:
            LOG.info("Waiting for RUNNING status and public TCP/22 mapping")
        time.sleep(max(0, min(5, startup_deadline - time.monotonic())))
    raise TimeoutError(f"Pod {pod_id} did not become reachable within {startup_seconds}s; terminating to save budget")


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


def parse_sam3_classes(value):
    def unique_object(pairs):
        result = {}
        for key, prompt in pairs:
            if key in result:
                raise ValueError(f"Duplicate SAM3 class: {key!r}")
            result[key] = prompt
        return result

    try:
        classes = json.loads(value, object_pairs_hook=unique_object)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid SAM3 class dictionary: {exc}") from exc
    if not isinstance(classes, dict) or not classes or any(
        not key.strip() or not isinstance(prompt, str) or not prompt.strip()
        for key, prompt in classes.items()
    ):
        raise argparse.ArgumentTypeError("SAM3 classes must be a non-empty JSON object mapping class names to non-empty text prompts")
    return classes


def main():
    global MAX_SECONDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="https://github.com/neskhodovskiy/cv-dt-01.git")
    parser.add_argument("--branch", default="develop")
    parser.add_argument("--limit", type=int, default=None, help="Override LIMIT in the notebook")
    parser.add_argument("--segformer-model", default=None, help="Override SEGFORMER_MODEL in the notebook")
    parser.add_argument("--sam3-classes", type=parse_sam3_classes, default=None,
                        help='Override SAM3_CLASSES with a JSON object, e.g. {"text":"printed text","logo":"brand logo"}')
    parser.add_argument("--dataset-url", default="https://files.nom.ua/uavisloc_rgb_512_386.zip",
                        help="Dataset ZIP URL (default: %(default)s)")
    parser.add_argument("--wait-minutes", type=int, default=0, help="0 waits indefinitely without renting a Pod")
    parser.add_argument("--dry-run", action="store_true", help="List eligible GPUs, never create a Pod")
    parser.add_argument("--min-gpu", type=min_gpu_rank, default=None, metavar="MODEL",
                        help="Only rent this GPU model or a faster one (approximate order): " + ", ".join(GPU_RANK))
    parser.add_argument("--no-result-cache", action="store_true", help="Recompute all model stages without reading or writing the persistent result cache")
    parser.add_argument("--allow-local-expiry", action="store_true", help="Allow CLI without server-side automatic termination; keep this host running")
    parser.add_argument("--ssh-timeout", type=int, default=SSH_STARTUP_SECONDS, help="Maximum seconds to wait for direct SSH (default 180)")
    parser.add_argument("--ssh-key", type=Path, help="Local SSH private key corresponding to the public key registered in RunPod")
    parser.add_argument("--volume-name", default=VOLUME_NAME, help="Persistent network volume name (reused by name)")
    parser.add_argument("--volume-size", type=int, default=VOLUME_SIZE_GB, help="New volume size in GB (existing volume is not resized)")
    parser.add_argument("--max-hours", type=float, default=MAX_SECONDS / 3600,
                        help=f"Maximum rental time in hours, 0.5 to {MAX_HOURS_LIMIT} (default %(default)g)")
    args = parser.parse_args()
    if not 0.5 <= args.max_hours <= MAX_HOURS_LIMIT:
        parser.error(f"--max-hours must be between 0.5 and {MAX_HOURS_LIMIT}")
    MAX_SECONDS = int(args.max_hours * 3600)
    if not os.environ.get("RUNPOD_API_KEY"):
        parser.error("Set RUNPOD_API_KEY in the environment")
    # Keep the Hugging Face token out of unrelated local subprocess environments.
    hf_token = os.environ.pop("HF_TOKEN", "")
    if "\n" in hf_token or "\r" in hf_token:
        parser.error("HF_TOKEN must be a single line")
    if args.limit is not None and not 1 <= args.limit:
        parser.error("--limit must be a positive number")
    if not 10 <= args.volume_size <= 4096:
        parser.error("--volume-size must be between 10 and 4096 GB")
    if not 10 <= args.ssh_timeout <= MAX_SECONDS - CLEANUP_SECONDS:
        parser.error(f"--ssh-timeout must be between 10 and {MAX_SECONDS - CLEANUP_SECONDS} seconds")
    if args.ssh_key:
        args.ssh_key = args.ssh_key.expanduser().resolve()
        if not args.ssh_key.is_file():
            parser.error("--ssh-key does not exist")
    if not args.repo.startswith("https://github.com/") or "@" in args.repo:
        parser.error("Use a GitHub HTTPS clone URL without embedded credentials")
    name = "cv-research-" + uuid.uuid4().hex[:12]
    output = ROOT / "runs" / name
    deadline_wait = time.monotonic() + args.wait_minutes * 60 if args.wait_minutes else float("inf")
    pod_id = None
    volume = None
    try:
        if args.min_gpu is not None:
            print("Minimum GPU:", GPU_RANK[args.min_gpu], "or faster:", ", ".join(GPU_RANK[:args.min_gpu + 1]), flush=True)
        if args.dry_run:
            # Read-only: show what a real run could rent, given the existing volume's data center.
            volume = find_volume(args.volume_name)
            print("Volume data center:", volume["dataCenter"] if volume else "none (a new volume would be created)", flush=True)
        if not args.dry_run:
            expiry_args = create_expiry_args(args.allow_local_expiry)
            # Fail before billing if the branch cannot be cloned with the supplied access.
            git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
            subprocess.run(clone_command(args.repo, args.branch), env=git_env,
                           stdout=subprocess.DEVNULL, check=True, timeout=30)
            volume = find_volume(args.volume_name)
            if volume:
                LOG.info("Reusing network volume %s (%s GB) in %s", volume["id"], volume["size"], volume["dataCenter"])
        while True:
            gpus = cli("gpu", "list")
            options = candidates(gpus, volume["dataCenter"] if volume else None, args.min_gpu)
            print("Eligible GPUs:", [(x[3], x[2]) for x in options], flush=True)
            if args.dry_run:
                return
            if not volume and options:
                center = preferred_center(gpus, options, args.min_gpu)
                if center:
                    volume = create_volume(args.volume_name, args.volume_size, center)
                    LOG.info("Persistent volume %s ready in %s; it will not be deleted automatically", volume["id"], volume["dataCenter"])
                    options = candidates(gpus, volume["dataCenter"])
                else:
                    LOG.info("No eligible GPU with a reported data center; waiting before creating storage")
                    options = []
            for _, _, price, gpu_id in options:
                print(f"Creating {gpu_id} at quoted ${price:.2f}/h; max rental {MAX_SECONDS // 60} minutes", flush=True)
                deadline = time.monotonic() + MAX_SECONDS
                # One create attempt only: an ambiguous response can mean a billable Pod was created.
                try:
                    created = cli("pod", "create", "--name", name, "--image", IMAGE,
                                  "--gpu-id", gpu_id, "--gpu-count", "1", "--cloud-type", "SECURE",
                                  "--container-disk-in-gb", "40", "--network-volume-id", volume["id"],
                                  "--data-center-ids", volume["dataCenter"], "--volume-mount-path", "/workspace",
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
        file_handler = logging.FileHandler(output / "local.log", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(file_handler)
        print(f"Pod ID: {pod_id}; output: {output}", flush=True)
        (output / "pod_id.txt").write_text(pod_id)
        (output / "volume_id.txt").write_text(volume["id"])
        ssh = wait_for_ssh(pod_id, deadline, output / "known_hosts", args.ssh_timeout, args.ssh_key)
        subprocess.run([*ssh, "mountpoint -q /workspace && test -w /workspace"], check=True,
                       timeout=min(20, remaining(deadline)))
        LOG.info("Cloning repository branch %s", args.branch)
        # Clone on the Pod. No host SSH agent or reusable GitHub credential is forwarded.
        token = os.environ.get("GITHUB_TOKEN", "")
        clone = shlex.join(clone_command(args.repo, args.branch, REMOTE_RESEARCH))
        # The token is passed over encrypted SSH stdin, never in argv or a Git URL.
        clone = 'IFS= read -r GITHUB_TOKEN; export GITHUB_TOKEN GIT_TERMINAL_PROMPT=0; ' + clone
        subprocess.run([*ssh, clone], input=token + "\n", text=True, check=True, timeout=remaining(deadline))
        LOG.info("Repository cloned; uploading worker")
        remote = (Path(__file__).resolve().parent / "worker.sh").read_text()
        worker = (Path(__file__).resolve().parent / "execute_notebook.py").read_text()
        setup = f"cd {REMOTE_RESEARCH} && mkdir -p runpod && cat > runpod/execute_notebook.py"
        subprocess.run([*ssh, setup], input=worker, text=True, check=True, timeout=remaining(deadline))
        preparation = (Path(__file__).resolve().parent / "prepare_dataset.py").read_text()
        setup = f"cd {REMOTE_RESEARCH} && cat > runpod/prepare_dataset.py"
        subprocess.run([*ssh, setup], input=preparation, text=True, check=True, timeout=remaining(deadline))
        limit = str(args.limit) if args.limit is not None else ""
        sam3_classes = json.dumps(args.sam3_classes, ensure_ascii=False) if args.sam3_classes is not None else ""
        command = f"cd {REMOTE_RESEARCH} && " + shlex.join([
            "bash", "-s", "--", limit, args.dataset_url, args.segformer_model or "", sam3_classes,
            "1" if args.no_result_cache else "",
        ])
        # Read the token from SSH stdin before passing the remaining script to bash.
        # An empty token preserves the existing HF_HOME authentication fallback.
        command = ('IFS= read -r HF_TOKEN && '
                   'if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; else unset HF_TOKEN; fi && '
                   + command)
        timed_out = False
        try:
            LOG.info("Starting dependency installation and notebook execution")
            subprocess.run([*ssh, command], input=hf_token + "\n" + remote, text=True, check=True,
                           timeout=max(1, remaining(deadline) - CLEANUP_SECONDS))
        except subprocess.TimeoutExpired:
            timed_out = True
            LOG.warning("Rental deadline reached; retaining completed query checkpoints and partial artifacts")
        finally:
            LOG.info("Retrieving available artifacts before termination")
            # Refresh HTML from the latest atomic JSON snapshot, including unfinished stages.
            try:
                subprocess.run([*ssh, f"cd {REMOTE_RESEARCH} && test -s results.json && .runpod-venv/bin/python research_report.py"],
                               check=True, timeout=min(15, remaining(deadline)))
            except Exception:
                LOG.info("Could not refresh partial HTML; retrieving available report")
            # Retrieve any completed or partial output before deleting ephemeral storage.
            for file in ("results.json", "results_report.html", "executed.ipynb", "run.log"):
                temporary = output / (file + ".part")
                try:
                    with temporary.open("wb") as sink:
                        subprocess.run([*ssh, "cat " + REMOTE_RESEARCH + "/" + file], stdout=sink,
                                       check=True, timeout=min(20, remaining(deadline)))
                    if temporary.stat().st_size:
                        temporary.replace(output / file)
                except Exception:
                    print(f"Could not retrieve {file}", flush=True)
                finally:
                    temporary.unlink(missing_ok=True)
        if timed_out:
            print(f"Partial results saved in {output}; rerun with the same parameters to resume compatible checkpoints.", flush=True)
            raise SystemExit(2)
        if not all((output / f).is_file() and (output / f).stat().st_size for f in ("results.json", "results_report.html", "executed.ipynb")):
            raise RuntimeError("Run completed without all required artifacts")
        print(f"Results saved in {output}", flush=True)
    finally:
        if pod_id:
            LOG.info("Terminating pod %s", pod_id)
            terminate(pod_id)


if __name__ == "__main__":
    LOG.setLevel(logging.INFO)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(console)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
