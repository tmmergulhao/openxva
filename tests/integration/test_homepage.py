"""Check the static site's links against the checkout without network access."""

import json
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs"


def test_aad_notebook_matches_rendered_tutorial() -> None:
    source = ROOT / "output/jupyter-notebook/aad-cva-mva.ipynb"
    page = (SITE / "reference/aad.html").read_text()
    assert 'href="reference/aad.html"' in (SITE / "index.html").read_text()
    assert f'href="{source.name}" download' in page
    assert (SITE / "reference" / source.name).read_bytes() == source.read_bytes()

    cells = json.loads(source.read_text())["cells"]
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    assert code and page.count('class="nb-cell"') == len(code)
    for number, cell in enumerate(code, 1):
        assert cell["execution_count"] == number
        assert escape("".join(cell["source"])) in page
        assert all(out.get("name") == "stdout" for out in cell["outputs"])
        result = "".join("".join(out["text"]) for out in cell["outputs"]).rstrip()
        if result:
            assert f"<samp>{escape(result)}</samp>" in page
    for label in ("Bilateral CVA", "Cleared MVA", "Repricing"):
        assert any(
            label in "".join(out["text"]) for cell in code for out in cell["outputs"]
        )


def test_homepage_sensitivities_match_aad_notebook() -> None:
    notebook = json.loads((SITE / "reference/aad-cva-mva.ipynb").read_text())
    table = next(
        text
        for cell in notebook["cells"]
        for output in cell.get("outputs", [])
        if "CVA USD" in (text := "".join(output["text"])) and "MVA USD" in text
    )
    expected = {}
    for line in table.splitlines()[1:]:
        field, rest = line.split(maxsplit=1)
        move, cva, mva, total = rest.rsplit(maxsplit=3)
        expected[field] = (move, {"total": total, "cva": cva, "mva": mva})

    html = (SITE / "index.html").read_text()
    rows = re.findall(
        r'<tr data-field="([^"]+)">.*?<td>([^<]+)</td><td>(.*?)</td>', html
    )
    assert len(rows) == len(expected) == 34
    assert {field for field, _, _ in rows} == expected.keys()
    assert all("pillar_times" not in field for field in expected)
    for label in ("Bilateral CVA", "Cleared MVA"):
        result = next(
            line
            for cell in notebook["cells"]
            for output in cell.get("outputs", [])
            for line in output["text"]
            if line.startswith(label)
        )
        assert f"{label} · USD</dt><dd>{result.split()[-2]}</dd>" in html
    for field, move, amounts in rows:
        values = dict(re.findall(r'<samp class="(\w+)">([^<]+)</samp>', amounts))
        assert (move, values) == expected[field]


class Homepage(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value and name == "id":
                self.ids.add(value)
            if value and name in {"href", "src"}:
                self.links.append(value)


def test_numbered_tutorials_and_available_lessons() -> None:
    folder = ROOT / "output/jupyter-notebook/tutorials"
    lessons = sorted(folder.glob("*.ipynb"))
    assert [p.name for p in lessons[:2]] == [
        "01-g2pp-rates-workflow.ipynb",
        "02-trades-and-pricing.ipynb",
    ]
    for number, path in enumerate(lessons, 1):
        assert path.name.startswith(f"{number:02}-")
        notebook = json.loads(path.read_text())
        assert notebook["cells"][0]["source"][0].startswith(f"# {number:02} · ")
        for cell in notebook["cells"]:
            if cell["cell_type"] == "markdown":
                for link in re.findall(
                    r"\]\(([^)]+\.ipynb)\)", "".join(cell["source"])
                ):
                    if not urlsplit(link).scheme:
                        assert (folder / link).is_file(), (path.name, link)

    html = (SITE / "index.html").read_text()
    section = html.split('<div id="lessons"', 1)[1].split("</section>", 1)[0]
    rail = Homepage()
    rail.feed("<div" + section)
    assert rail.links == [
        f"https://github.com/tmmergulhao/openxva/blob/main/{path.relative_to(ROOT).as_posix()}"
        for path in lessons[:2]
    ]
    assert section.count('aria-disabled="true"') == 4


def test_homepage_targets() -> None:
    pages = {}
    for file in SITE.rglob("*.html"):
        page = Homepage()
        page.feed(file.read_text(encoding="utf-8"))
        pages[file] = page

    reference = SITE / "reference"
    for source in (ROOT / "reference/pages").glob("*.md"):
        assert reference / source.with_suffix(".html").name in pages

    # Search results are links too, even though they are rendered by JavaScript.
    script = (reference / "lookup.js").read_text(encoding="utf-8")
    entries = json.loads(script.removeprefix("const sections = ").removesuffix(";\n"))
    targets = {entry[0] for entry in entries}
    assert {urlsplit(link).path for link in targets} == {
        path.name for path in pages if path.parent == reference
    }
    pages[reference / "index.html"].links.extend(targets)

    notebooks = set()
    for file, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            path = unquote(url.path)
            if url.netloc == "github.com":
                for kind in ("blob", "tree"):
                    prefix = f"/tmmergulhao/openxva/{kind}/main/"
                    if path.startswith(prefix):
                        target = ROOT / path.removeprefix(prefix)
                        if kind == "blob":
                            assert target.is_file(), link
                            if target.suffix == ".ipynb":
                                notebooks.add(target)
                        else:
                            assert target.is_dir(), link
            elif not url.scheme:
                target = (file.parent / path).resolve() if path else file
                assert target.is_relative_to(SITE) and target.is_file(), (file, link)
                if target.suffix == ".ipynb":
                    source = ROOT / "output/jupyter-notebook" / target.name
                    assert target.read_bytes() == source.read_bytes(), link
                    notebooks.add(source)
                if url.fragment:
                    assert unquote(url.fragment) in pages[target].ids, (file, link)

    # Each notebook linked by the website should have a complete saved run.
    greeks = ROOT / "output/jupyter-notebook/pytree-greeks.ipynb"
    assert greeks in notebooks
    assert (
        'href="pytree-greeks.ipynb" download'
        in (reference / "pytrees.html").read_text()
    )
    for notebook in notebooks:
        cells = json.loads(notebook.read_text())["cells"]
        code = [c for c in cells if c["cell_type"] == "code"]
        assert code, notebook
        for number, cell in enumerate(code, 1):
            assert cell["execution_count"] == number, (notebook, number)
            for output in cell["outputs"]:
                assert output["output_type"] != "error", (notebook, number)
