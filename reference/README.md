# OpenXVA data guide and Python API

Open `docs/reference/index.html` in a browser from a local checkout. The generated site includes search, a clickable data flow diagram and links to the Python definitions. Press `/` to look up a field or function. Search runs locally.

## Read on GitHub

- [Run a first risk calculation](pages/walkthrough.md) and inspect the [JSON parameters](../examples/g2pp_parameters.json).
- [Differentiate CVA and MVA in an executed notebook](../output/jupyter-notebook/aad-cva-mva.ipynb), [check rates and credit Greeks](../output/jupyter-notebook/pytree-greeks.ipynb) and inspect the [complete PyTree catalogue](pages/pytrees.md).
- Follow [market scenarios](pages/markets.md), [products](pages/products.md) and [bookings](pages/bookings.md) into [risk and margin results](pages/results.md).
- Check the [termination datasets](pages/datasets.md) and [optional flow MVA exports](pages/research.md).

## Rebuild the site

From the repository root, use Python 3.12 and uv. The [MkDocs configuration](../mkdocs.yml) builds only into `docs/reference/`. MkDocs cleans that directory on each build, so edit the [source pages](pages/) and [theme](theme/) here.

```sh
uvx --python 3.12 --from mkdocs==1.6.1 mkdocs build --strict
uv run --locked pytest -q tests/integration/test_homepage.py
```

The [build hook](catalogue.py) reads the JSON example, extracts records and signatures from `src/openxva` using the Python syntax tree and indexes each page for search. Rebuild after changing a public declaration, an example input or a guide. Review the generated changes alongside their sources. The build needs neither a JAX runtime nor the local research files.

Edit the AAD tutorial in `output/jupyter-notebook/aad-cva-mva.ipynb`. Restart the kernel, run all cells in order and save before rebuilding. The page displays the saved Python cells and standard output. The build copies this notebook and `output/jupyter-notebook/pytree-greeks.ipynb` into the guide for download. Edit both notebooks at their source and rebuild before publishing.

To preview the complete website, including the original homepage, serve the generated files locally.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Visit [the local guide](http://127.0.0.1:8000/reference/index.html). Building the site does not deploy it.
