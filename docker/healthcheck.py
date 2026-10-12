"""Docker health check: the API answers and the worker and watch folder are running."""

import json
import os
import sys
import urllib.request

url = f"http://127.0.0.1:{os.environ.get('CS_API_PORT', '8765')}/health"
try:
    with urllib.request.urlopen(url, timeout=8) as r:
        health = json.load(r)
except OSError as e:
    sys.exit(f"unhealthy: {e}")
if not (health.get("status") == "ok" and health.get("worker") and health.get("watcher")):
    sys.exit(f"unhealthy: {health}")
