#!/usr/bin/env python3
"""Демо конвеєра локалізації (demo.py) на GPU RunPod: орендувати Pod, запустити, забрати звіт, видалити Pod.

На Pod-і працює той самий demo.py, що й локально, з профілем requirements-runpod.txt (CUDA). Код і набір
(типово demo_data/) пакуються з локальної теки, тож пушити зміни на GitHub не треба. Повторно
використовує runpod_research.py: пошук GPU до $0.50/год, мережевий том cv-dt-01-cache (кеш ваг і pip),
SSH і видалення Pod-а у finally. Новий том цей скрипт не створює.

    export RUNPOD_API_KEY=...
    python runpod/runpod_demo.py --dry-run                           # які GPU доступні, без оренди
    python runpod/runpod_demo.py --allow-local-expiry                # demo_data/, L0 і L1 → demo_out_runpod/
    python runpod/runpod_demo.py --data ../data/uavisloc_rgb_512 --demo-args "--queries 20"

Звіт: demo_out_runpod/demo_report.html. Ліміт оренди — --max-hours (типово 0.5 год, ≈ $0.25).
"""
import argparse
import io
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runpod"))
import runpod_research as rr  # noqa: E402

CODE = ["localization", "demo.py", "research_semantic.py", "requirements-common.txt", "requirements-runpod.txt",
        "runpod/demo_worker.sh", "docs/architecture"]
REMOTE = "/tmp/demo"


def bundle(data: Path) -> bytes:
    buf = io.BytesIO()
    skip = lambda t: None if "__pycache__" in t.name else t  # noqa: E731
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in CODE:
            tar.add(ROOT / name, arcname=name, filter=skip)
        tar.add(data, arcname="data", filter=skip)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "demo_data", help="набір у форматі курсової")
    p.add_argument("--demo-args", default="--mode both", help="аргументи demo.py на Pod-і")
    p.add_argument("--out", type=Path, default=ROOT / "demo_out_runpod")
    p.add_argument("--gpu", default="RTX 4000 Ada", help="бажаний GPU (як у курсовій); інший — лише з --any-gpu")
    p.add_argument("--any-gpu", action="store_true", help="якщо бажаного немає — найкращий доступний до $0.50/год")
    p.add_argument("--max-hours", type=float, default=0.5)
    p.add_argument("--volume-name", default=rr.VOLUME_NAME)
    p.add_argument("--ssh-key", type=Path)
    p.add_argument("--allow-local-expiry", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not os.environ.get("RUNPOD_API_KEY"):
        p.error("задайте RUNPOD_API_KEY у середовищі")
    if not (a.data / "queries").is_dir():
        p.error(f"{a.data}: немає queries/")
    rr.MAX_SECONDS = int(a.max_hours * 3600)
    volume = rr.find_volume(a.volume_name)
    if volume is None:
        p.error(f"том {a.volume_name!r} не знайдено; створіть його прогоном runpod_research.py")
    print("Том:", volume["id"], volume["dataCenter"], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    pod_id, deadline = None, time.monotonic() + rr.MAX_SECONDS
    try:
        expiry = [] if a.dry_run else rr.create_expiry_args(a.allow_local_expiry)
        while not pod_id:
            options = rr.candidates(rr.cli("gpu", "list"), volume["dataCenter"])
            print("Доступні GPU:", [(o[3], o[2]) for o in options], flush=True)
            if a.dry_run:
                return
            wanted = [o for o in options if rr.gpu_rank(o[3]) == rr.min_gpu_rank(a.gpu)]
            for _, _, price, gpu_id in wanted or (options if a.any_gpu else []):
                print(f"Створюю {gpu_id} за ${price:.2f}/год, ліміт {rr.MAX_SECONDS // 60} хв", flush=True)
                deadline = time.monotonic() + rr.MAX_SECONDS
                name = "uav-demo-" + time.strftime("%H%M%S")
                try:
                    pod_id = rr.cli("pod", "create", "--name", name, "--image", rr.IMAGE, "--gpu-id", gpu_id,
                                    "--gpu-count", "1", "--cloud-type", "SECURE", "--container-disk-in-gb", "40",
                                    "--network-volume-id", volume["id"], "--data-center-ids", volume["dataCenter"],
                                    "--volume-mount-path", "/workspace", "--ports", "22/tcp",
                                    "--min-cuda-version", "12.9", *expiry, timeout=90)["id"]
                except Exception as exc:
                    matches = [x for x in rr.api("pods")["pods"] if x["name"] == name]
                    if len(matches) == 1:
                        pod_id = matches[0]["id"]
                    if not matches and rr.is_capacity_error(exc):
                        continue
                    if not pod_id:
                        raise
                break
            if not pod_id:
                print("Бажаного GPU немає; чекаю 30 с (або запустіть з --any-gpu)", flush=True)
                time.sleep(30)
        ssh = rr.wait_for_ssh(pod_id, deadline, a.out / "known_hosts", rr.SSH_STARTUP_SECONDS, a.ssh_key)
        subprocess.run([*ssh, f"mkdir -p {REMOTE} && tar xz -C {REMOTE}"], input=bundle(a.data), check=True,
                       timeout=rr.remaining(deadline))
        cmd = shlex.join(["bash", f"{REMOTE}/runpod/demo_worker.sh", a.demo_args])
        try:
            subprocess.run([*ssh, cmd], check=True, timeout=max(1, rr.remaining(deadline) - rr.CLEANUP_SECONDS))
        finally:
            try:
                data = subprocess.run([*ssh, f"tar cz -C {REMOTE} demo_out run.log"], capture_output=True, check=True,
                                      timeout=min(120, max(1, rr.remaining(deadline)))).stdout
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                    for m in tar.getmembers():
                        if m.isfile() and ".." not in Path(m.name).parts:
                            target = a.out / Path(m.name).name
                            target.write_bytes(tar.extractfile(m).read())
                            print("→", target, flush=True)
            except Exception as exc:
                print(f"Не вдалося забрати результати: {type(exc).__name__}: {exc}", flush=True)
    finally:
        if pod_id:
            rr.terminate(pod_id)


if __name__ == "__main__":
    main()
