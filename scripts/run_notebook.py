"""Execute ML.ipynb in a fresh kernel. Write it back only when every cell succeeds."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    path = Path("ML.ipynb")
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=3600, kernel_name="python3").execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)


if __name__ == "__main__":
    main()
