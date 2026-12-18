"""Check the static site's links against the checkout without network access."""

import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "docs"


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
                        else:
                            assert target.is_dir(), link
            elif not url.scheme:
                target = (file.parent / path).resolve() if path else file
                assert target.is_relative_to(SITE) and target.is_file(), (file, link)
                if url.fragment:
                    assert unquote(url.fragment) in pages[target].ids, (file, link)
