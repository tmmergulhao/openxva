"""Execute the research notebook in a fresh kernel and save completed outputs."""

import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    notebook = Path(__file__).with_name("flow_mva.ipynb").resolve()
    os.chdir(notebook.parent)
    document = nbformat.read(notebook, as_version=4)
    NotebookClient(document, timeout=None, kernel_name="python3").execute()
    nbformat.validate(document)
    pending = notebook.with_suffix(".tmp")
    nbformat.write(document, pending)
    pending.replace(notebook)
    print(f"Completed {notebook}")


if __name__ == "__main__":
    main()
