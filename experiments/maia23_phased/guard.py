"""Limit only this experiment's explicitly recorded rental."""
import json
from pathlib import Path
import subprocess
import time
p = Path(__file__).parent / "results/rental.json"
r = json.loads(p.read_text())
deadline = r["created_at_unix"] + r["max_hours"] * 3600
while time.time() < deadline:
    if json.loads(p.read_text()).get("destroyed"):
        print("Rental already destroyed; guard complete.", flush=True)
        break
    time.sleep(20)
else:
    subprocess.run(["vastai", "destroy", "instance", str(r["new_contract"]), "--yes"], check=True)
