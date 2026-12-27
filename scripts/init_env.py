"""Generate secrets once, never print or overwrite credentials."""

import os
import secrets
from pathlib import Path


def main() -> None:
    text = Path(".env.example").read_text()
    for name in ("POSTGRES_PASSWORD", "JWT_SECRET", "ADMIN_PASSWORD"):
        text = text.replace(name + "=\n", name + "=" + secrets.token_hex(32) + "\n")
    try:
        fd = os.open(".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print("Существующий .env оставлен без изменений")
        return
    with os.fdopen(fd, "w") as file:
        file.write(text)


if __name__ == "__main__":
    main()
