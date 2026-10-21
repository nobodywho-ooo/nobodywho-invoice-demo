import os
import threading
import time
import urllib.request
import webbrowser

import uvicorn

PORT = int(os.environ.get("PORT", "8000"))


def open_browser() -> None:
    url = f"http://localhost:{PORT}"
    while True:
        try:
            with urllib.request.urlopen(url=f"{url}/health", timeout=1):
                break
        except OSError:
            time.sleep(0.5)
    webbrowser.open(url=url)


if __name__ == "__main__":
    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run(app="main:app", host="127.0.0.1", port=PORT)
