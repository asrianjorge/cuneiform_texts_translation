"""Obtain a short-lived JWT for local curl examples without credentials in shell history."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


def main() -> None:
    env = {}
    for line in Path(".env").read_text().splitlines():
        if line.startswith(("ADMIN_USER=", "ADMIN_PASSWORD=")):
            name, value = line.split("=", 1)
            env[name] = value.strip().strip("\"'")
    port = int(os.environ.get("API_PORT", 8000))
    req = Request(
        f"http://127.0.0.1:{port}/auth/token",
        data=json.dumps(
            {"username": env["ADMIN_USER"], "password": env["ADMIN_PASSWORD"]}
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=10) as response:
        print(json.load(response)["access_token"])


if __name__ == "__main__":
    main()
