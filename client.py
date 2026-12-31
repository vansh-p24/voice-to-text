"""Send an audio file to the API:  python client.py recording.mp3 [language] [task]"""
import os
import sys

import requests  # pip install requests

if len(sys.argv) < 2:
    print("Usage: python client.py <audio-file> [language] [task]", file=sys.stderr)
    sys.exit(2)

url = os.getenv("STT_URL", "http://localhost:8000/v1/transcribe")
audio_path = sys.argv[1]
language = sys.argv[2] if len(sys.argv) > 2 else ""
task = sys.argv[3] if len(sys.argv) > 3 else "transcribe"

with open(audio_path, "rb") as f:
    res = requests.post(
        url,
        headers={"X-API-Key": os.getenv("STT_API_KEY", "dev-key")},
        files={"file": f},
        data={"language": language, "task": task},
        timeout=600,
    )

try:
    payload = res.json()
except ValueError:
    payload = res.text

print(res.status_code, payload)
if not res.ok:
    sys.exit(1)
