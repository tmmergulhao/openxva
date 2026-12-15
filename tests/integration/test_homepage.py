"""Check the static site's links against the checkout without network access."""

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
    page = Homepage()
    page.feed((SITE / "index.html").read_text(encoding="utf-8"))
    for link in page.links:
        url = urlsplit(link)
        path = unquote(url.path)
        if url.netloc == "github.com":
            for kind in ("blob", "tree"):
                prefix = f"/tmmergulhao/openxva/{kind}/main/"
                if path.startswith(prefix):
                    target = ROOT / path.removeprefix(prefix)
                    assert target.is_file() if kind == "blob" else target.is_dir(), link
        elif not url.scheme:
            if path:
                assert (SITE / path).is_file(), link
            elif url.fragment:
                assert url.fragment in page.ids, link
