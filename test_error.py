import requests
import json
import time
import subprocess

p = subprocess.Popen(["python3", "-m", "uvicorn", "app.api.main:app", "--port", "8002"])
time.sleep(2)
try:
    print("Ingesting...")
    res = requests.post("http://127.0.0.1:8002/api/ingest", json={"url": "https://github.com/tiangolo/fastapi"})
    repo_id = res.json()["repo_id"]
    print("Repo:", repo_id)
    
    print("Explaining...")
    res = requests.get(f"http://127.0.0.1:8002/api/explain/{repo_id}?target=index")
    print(res.status_code)
    print(res.text[:200])
finally:
    p.kill()
