"""Wait on Boat for the final Modal checkpoint and run the staged 70-game evaluation."""
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


settings_file = Path(__file__).with_name("study.json")
settings = json.loads(settings_file.read_text()) if settings_file.exists() else {}
ROOT = Path.home() / "brawl-boat" / settings.get("study", "history-32-20261124")
CALL = settings.get("call_id", "fc-01M86Z8M4M9343NBJAGAQGN70C")
EXPIRES = settings.get("expires", 1795586400)


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def fetch(url, route, key):
    request = Request(url + route, headers={"Authorization": "Bearer " + key})
    return urlopen(request, timeout=120)


def download(url, key):
    with fetch(url, "/manifest", key) as response:
        manifest = json.load(response)
        if manifest["call_id"] != CALL:
            raise ValueError("unexpected Modal call")
        if response.status == 202 and manifest["state"] == "training":
            return False
        if response.status != 200 or manifest["state"] != "ready":
            raise ValueError("unexpected manifest state")
    record = manifest["endpoint"]
    target = ROOT / f"policy-step-{int(record['step']):07d}.pt"
    if (record["endpoint_seconds"] != settings.get("endpoint_seconds", 14400) or target.name != record["checkpoint"]
            or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
        raise ValueError("unexpected checkpoint manifest")
    part = target.with_suffix(".download")
    try:
        with fetch(url, "/checkpoint", key) as response, part.open("wb") as dest:
            if response.status != 200:
                raise ValueError("checkpoint unavailable")
            shutil.copyfileobj(response, dest, 1024 * 1024)
        with part.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != record["sha256"]:
                raise OSError("checkpoint transfer checksum mismatch")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    save(ROOT / "complete.json", record)
    return True


def main():
    if (ROOT / "status.json").exists() and json.loads((ROOT / "status.json").read_text())["state"] == "complete":
        return
    if not (ROOT / "complete.json").is_file():
        key = (ROOT / ".handoff-key").read_text().strip()
        url = (ROOT / "handoff-url").read_text().strip()
        while time.time() < EXPIRES:
            try:
                if download(url, key):
                    break
                state = "waiting_for_final_checkpoint"
            except HTTPError as error:
                if error.code < 500 and error.code not in {408, 429}:
                    raise
                state = f"retrying_http_{error.code}"
            except (URLError, TimeoutError, OSError, HTTPException) as error:
                state = f"retrying_{type(error).__name__}"
            save(ROOT / "handoff.json", dict(state=state, call_id=CALL, checked=time.time()))
            time.sleep(60)
        else:
            raise TimeoutError("the checkpoint transfer window ended")
    save(ROOT / "handoff.json", dict(state="evaluating", call_id=CALL, checked=time.time()))
    command = ["sudo", "-n", "ip", "netns", "exec", "brawl-local-matches", "sudo", "-nu", "user", "-H",
               "env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
               "/home/user/brawl-policy-env/bin/python", str(ROOT / "evaluate.py")]
    with (ROOT / "controller.log").open("a") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    status = json.loads((ROOT / "status.json").read_text())
    if (status["state"], status["accepted"], status["total"]) != ("complete", 70, 70):
        raise ValueError("incomplete evaluation")
    save(ROOT / "handoff.json", dict(state="complete", accepted=70, total=70, checked=time.time()))
    (ROOT / ".handoff-key").unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save(ROOT / "handoff.json", dict(state="failed", error=str(error), checked=time.time()))
        raise
