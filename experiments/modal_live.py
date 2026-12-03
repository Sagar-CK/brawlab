"""Print the ids of Modal apps that are not stopped (reads `modal app list --json` on stdin)."""
import json, sys
apps = json.load(sys.stdin)
for a in apps:
    state = next((str(v) for k, v in a.items() if k.lower() == "state"), "")
    app_id = next((str(v) for k, v in a.items() if k.lower().replace(" ", "_") in ("app_id", "id")), "")
    if app_id and "stopped" not in state.lower():
        print(app_id)
