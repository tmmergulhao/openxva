"""MkDocs hooks. Read declarations without importing JAX or executing examples."""

import ast
import json
import re
from html import escape, unescape
from pathlib import Path

from mkdocs.structure.files import File

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/openxva"
NOTEBOOKS = ROOT / "output/jupyter-notebook"
AAD = NOTEBOOKS / "aad-cva-mva.ipynb"
GREEKS = NOTEBOOKS / "pytree-greeks.ipynb"
REPO = "https://github.com/tmmergulhao/openxva/blob/main/"


def public_objects():
    """Use the public package exports and definitions in standalone modules."""
    for path in sorted(SOURCE.glob("[!_]*")):
        if path.is_dir():
            path = path / "__init__.py"
        if path.suffix != ".py" or not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if path.name == "__init__.py":
            group = path.parent.name
            exports = next(
                ast.literal_eval(stmt.value)
                for stmt in tree.body
                if isinstance(stmt, ast.Assign)
                and ast.unparse(stmt.targets[0]) == "__all__"
            )
            for stmt in tree.body:
                if not isinstance(stmt, ast.ImportFrom):
                    continue
                source = path.parent if stmt.level else ROOT / "src"
                file = source.joinpath(*stmt.module.split(".")).with_suffix(".py")
                names = {alias.name for alias in stmt.names} & set(exports)
                if names:
                    yield group, file, names
        else:
            yield path.stem, path, None


def declaration(node: ast.FunctionDef | ast.ClassDef) -> str:
    """Show declared fields, methods and parameters, excluding PyTree plumbing."""
    if isinstance(node, ast.FunctionDef):
        result = f" -> {ast.unparse(node.returns)}" if node.returns else ""
        return f"{node.name}({ast.unparse(node.args)}){result}"
    lines = []
    for field in node.body:
        if isinstance(field, ast.AnnAssign):
            lines.append(ast.unparse(field))
        if isinstance(field, ast.FunctionDef) and not field.name.startswith(
            ("_", "tree_")
        ):
            if any(ast.unparse(d) == "property" for d in field.decorator_list):
                lines.append(f"{field.name}: {ast.unparse(field.returns)}  # property")
            else:
                lines.append(declaration(field))
    return "\n".join(lines)


def api_markdown() -> str:
    groups = {}
    for group, path, names in public_objects():
        entries = groups.setdefault(group, {})
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                continue
            if node.name.startswith("_") or (
                names is not None and node.name not in names
            ):
                continue
            # CreditTerms is also re-exported by openxva.network.
            if group == "network" and node.name == "CreditTerms":
                continue
            source = f"{REPO}{path.relative_to(ROOT)}#L{node.lineno}"
            entries[node.name] = (
                f"### {node.name}\n\n[Source]({source})\n\n"
                f"```text\n{declaration(node)}\n```"
            )
    sections = []
    for group in sorted(groups):
        sections.append(f"## openxva.{group}")
        sections.extend(
            groups[group][key] for key in sorted(groups[group], key=str.lower)
        )
    return "\n\n".join(sections)


def on_files(files, *, config, **kwargs):
    """Serve executed notebooks alongside the guide."""
    for notebook in (AAD, GREEKS):
        files.append(File.generated(config, notebook.name, abs_src_path=str(notebook)))
    return files


def aad_markdown(markdown: str) -> str:
    """Render the saved Python cells and their plain stdout without running JAX."""
    intro, *cells = json.loads(AAD.read_text())["cells"]
    blocks = []
    count = 0
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            blocks.append(source)
            continue
        count += 1
        if cell["cell_type"] != "code" or cell["execution_count"] != count:
            raise ValueError(f"Restart and run all cells in {AAD.name}")
        outputs = []
        for output in cell["outputs"]:
            if output["output_type"] != "stream" or output["name"] != "stdout":
                raise ValueError(f"Unexpected output in {AAD.name} cell {count}")
            outputs.extend(output["text"])
        result = "".join(outputs).rstrip()
        block = (
            f'<div class="nb-cell"><div class="nb-input">'
            f'<span class="nb-prompt">In [{count}]</span>'
            f'<pre><code class="language-python">{escape(source)}</code></pre></div>'
        )
        if result:
            block += (
                '<div class="nb-result"><span class="nb-prompt">Output</span>'
                f"<pre><samp>{escape(result)}</samp></pre></div>"
            )
        blocks.append(block + "</div>")
    return markdown.replace("<!-- intro -->", "".join(intro["source"])).replace(
        "<!-- cells -->", "\n\n".join(blocks)
    )


def on_page_markdown(markdown: str, *, page, **kwargs) -> str:
    # Raw HTML links should also work when browsing the source on GitHub.
    markdown = markdown.replace(
        'href="https://tmmergulhao.github.io/openxva/reference/', 'href="'
    )
    if page.file.src_uri == "aad.md":
        return aad_markdown(markdown)
    if page.file.src_uri == "pytrees.md":
        rows = []
        tuples = []
        for path in sorted(SOURCE.rglob("*.py")):
            module = "openxva." + ".".join(
                path.relative_to(SOURCE).with_suffix("").parts
            )
            for node in ast.parse(path.read_text()).body:
                if not isinstance(node, ast.ClassDef):
                    continue
                decorators = [ast.unparse(d) for d in node.decorator_list]
                link = f"[{node.name}]({REPO}{path.relative_to(ROOT)}#L{node.lineno})"
                if any("register_" in d for d in decorators):
                    kind = (
                        "Custom flattening"
                        if any("pytree_node" in d for d in decorators)
                        else "Dataclass"
                    )
                    rows.append(f"| {link} | `{module}` | {kind} |")
                if any(ast.unparse(base) == "NamedTuple" for base in node.bases):
                    tuples.append(f"| {link} | `{module}` | NamedTuple |")
        return markdown.replace("<!-- registrations -->", "\n".join(rows)).replace(
            "<!-- namedtuples -->", "\n".join(tuples)
        )
    if page.file.src_uri == "api.md":
        return markdown.replace("<!-- api -->", api_markdown())
    if page.file.src_uri == "configuration.md":
        example = ROOT / "examples/g2pp_parameters.json"
        return markdown.replace("<!-- settings -->", example.read_text().strip())
    return markdown


def on_post_template(output: str, *, template_name: str, **kwargs) -> str:
    # No canonical site URL until deployment. Skip MkDocs' empty sitemap.
    return "" if template_name == "sitemap.xml" else output


def on_env(env, *, files, config, **kwargs):
    """Index each rendered section. A local script also works over file://."""
    env.trim_blocks = env.lstrip_blocks = env.keep_trailing_newline = True
    entries = []
    for file in sorted(files.documentation_pages(), key=lambda f: f.src_uri):
        page = file.page
        parts = re.split(r'<h[123] id="([^"]+)">(.+?)</h[123]>', page.content)
        for anchor, label, body in zip(
            parts[1::3], parts[2::3], parts[3::3], strict=True
        ):
            words = unescape(re.sub(r"<[^>]+>", " ", body))
            entries.append(
                [
                    f"{file.dest_uri}#{anchor}",
                    page.title,
                    unescape(label),
                    " ".join(words.split()),
                ]
            )
    index = Path(config.site_dir) / "lookup.js"
    index.parent.mkdir(exist_ok=True, parents=True)
    index.write_text("const sections = " + json.dumps(entries, indent=2) + ";\n")
    return env
