"""Read-only transfer of this run's sealed checkpoint to the France evaluator."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import time

import modal


config_text = os.environ.get("BRAWL_TRANSFER_CONFIG", "{}")
settings = json.loads(config_text)
app = modal.App(settings.get("transfer_app", "brawl-lab-history-32-transfer"))
study = modal.Volume.from_name("brawl-lab-state").with_mount_options(
    read_only=True, sub_path="/runs/" + settings.get("study", "history-32-20261124")
)
CALL = settings.get("call_id", "fc-01M86Z8M4M9343NBJAGAQGN70C")
EXPIRES = settings.get("expires", 1795586400)


def serve(environ, start_response):
    def respond(status, value):
        payload = json.dumps(value).encode()
        start_response(status, [("Content-Type", "application/json"), ("Content-Length", str(len(payload))),
                                ("Cache-Control", "no-store")])
        return [payload]

    expected = os.environ.get("BOAT_HANDOFF_SHA256", "")
    auth = environ.get("HTTP_AUTHORIZATION", "")
    scheme, _, key = auth.partition(" ")
    if (scheme != "Bearer" or not expected or
            not hmac.compare_digest(hashlib.sha256(key.encode()).hexdigest(), expected)):
        return respond("403 Forbidden", {})
    path = environ["PATH_INFO"]
    endpoint_seconds = 14400
    seal_name = "complete.json"
    if settings.get("allocation_hours"):
        prefix, _, route = path.lstrip("/").partition("/")
        releases = {f"{hours}h": hours for hours in settings["allocation_hours"]}
        if prefix not in releases:
            return respond("404 Not Found", {})
        endpoint_seconds = 3600 * releases[prefix]
        seal_name = f"release-{prefix}.json"
        path = "/" + route
    if path not in {"/manifest", "/checkpoint"} or environ["REQUEST_METHOD"] != "GET":
        return respond("404 Not Found", {})
    if time.time() >= EXPIRES:
        return respond("410 Gone", {"error": "transfer expired"})
    study.reload()
    root = Path("/study")
    if json.loads((root / "call.json").read_bytes())["call_id"] != CALL:
        return respond("409 Conflict", {"error": "unexpected training call"})
    seal = root / seal_name
    if not seal.is_file() and (root / "failure.json").is_file():
        return respond("409 Conflict", {"error": "training failed"})
    if not seal.is_file():
        return respond("202 Accepted", {"state": "training", "call_id": CALL})
    record = json.loads(seal.read_bytes())
    name = f"policy-step-{int(record['step']):07d}.pt"
    if (record["endpoint_seconds"] != endpoint_seconds or record["checkpoint"] != name
            or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
        return respond("409 Conflict", {"error": "unexpected training endpoint"})
    if settings.get("parent_policy_sha256") and (
            record.get("call_id") != CALL or record.get("parent_policy_sha256") != settings["parent_policy_sha256"]):
        return respond("409 Conflict", {"error": "unexpected continuation parent"})
    if path == "/manifest":
        return respond("200 OK", {"state": "ready", "call_id": CALL, "endpoint": record})
    weights = root / settings.get("model_dir", "w256-s101-h32") / name
    stream = weights.open("rb")
    start_response("200 OK", [("Content-Type", "application/octet-stream"),
                              ("Content-Length", str(os.fstat(stream.fileno()).st_size)),
                              ("Cache-Control", "no-store")])

    def blocks():
        with stream:
            while chunk := stream.read(1024 * 1024):
                yield chunk
    return blocks()


@app.function(volumes={"/study": study}, cpu=0.125, memory=256, max_containers=1, timeout=180,
              scaledown_window=5, env={"BOAT_HANDOFF_SHA256": os.environ.get("BOAT_HANDOFF_SHA256", ""),
                                       "BRAWL_TRANSFER_CONFIG": config_text})
@modal.wsgi_app()
def transfer():
    return serve
