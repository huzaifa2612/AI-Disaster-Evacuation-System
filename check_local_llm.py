import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

payload = {
    "model": "llama3.2:3b",
    "prompt": "Reply with exactly the word READY.",
    "stream": False,
    "keep_alive": 0,
    "options": {
        "temperature": 0,
        "num_ctx": 512,
        "num_predict": 8,
        "num_batch": 16,
    },
}

request = Request(
    "http://127.0.0.1:11434/api/generate",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

print("Testing existing local model...", flush=True)

try:
    with urlopen(request, timeout=180) as response:
        result = json.load(response)

    reply = result.get("response", "").strip()

    if result.get("done") and reply:
        print("Model response:", reply)
        print("Local model response: RECEIVED")
    else:
        print("Incomplete or empty response:", result)

except HTTPError as error:
    print("Ollama HTTP error:", error.code)
    print(error.read().decode("utf-8", errors="replace"))

except URLError as error:
    print("Cannot connect to Ollama:", error.reason)

except TimeoutError:
    print("Request timed out. Model response is not verified.")