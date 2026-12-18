// Search stays local, including when the HTML is opened directly from disk.
const get = id => document.getElementById(id);
const menu = get("menu");
const narrow = matchMedia("(max-width: 800px)");
function expand(open) {
  menu.setAttribute("aria-expanded", String(open));
  get("links").hidden = !open;
}
function fitMenu() {
  menu.hidden = !narrow.matches;
  expand(!narrow.matches);
}
fitMenu();
narrow.addEventListener("change", fitMenu);
menu.addEventListener("click", () => expand(get("links").hidden));

const finder = get("finder");
const query = get("query");
const matches = get("matches");
const normalise = s => s.toLowerCase().replace(/[._\s-]+/g, " ").trim();
function search() {
  const input = normalise(query.value.trim());
  const words = input.split(/\s+/);
  const hits = [];
  for (const [url, page, title, body] of sections) {
    const name = normalise(title);
    const haystack = normalise([title, page, body].join(" "));
    if (!input ? !url.startsWith("index.html") : !words.every(w => haystack.includes(w))) continue;
    // Keep exact field names ahead of incidental matches on individual words.
    let score = 0;
    if (haystack.includes(input)) score = 1;
    if (name.includes(input)) score = 2;
    if (name.replaceAll(" ", "") === input.replaceAll(" ", "")) score = 3;
    if (name === input) score = 4;
    hits.push({url, page, title, score});
  }
  hits.sort((a, b) => b.score - a.score);
  get("count").textContent = !input ? "Start here" : hits.length
    ? hits.length + (hits.length === 1 ? " result" : " results") : "No results. Try a field like im_posted.";
  matches.replaceChildren();
  for (const hit of hits) {
    const link = document.createElement("a");
    link.href = hit.url;
    link.textContent = hit.title;
    const detail = document.createElement("small");
    detail.textContent = hit.page;
    link.append(detail);
    matches.append(link);
  }
  matches.scrollTop = 0;
}
function openSearch() {
  query.value = "";
  search();
  finder.showModal();
  query.focus();
}
get("search").hidden = false;
get("search").addEventListener("click", openSearch);
get("close").addEventListener("click", () => finder.close());
finder.addEventListener("click", e => {
  if (e.target === finder || e.target.closest("a")) finder.close();
});
query.addEventListener("input", search);
query.addEventListener("keydown", e => {
  if (e.key === "Enter") matches.querySelector("a")?.click();
  if (e.key === "ArrowDown") matches.querySelector("a")?.focus();
});
document.addEventListener("keydown", e => {
  if (e.key === "/" && !finder.open && !e.metaKey && !e.ctrlKey && !e.altKey) {
    e.preventDefault();
    openSearch();
  }
});

// Highlight the section currently being read and keep wide tables scrollable.
const anchors = [...document.querySelectorAll("#outline a")];
const headings = anchors.map(link => document.getElementById(link.hash.slice(1)));
function markHeading() {
  const active = headings.findLastIndex(h => h.getBoundingClientRect().top <= 124);
  anchors.forEach((link, i) => link.classList.toggle("active", i === active));
}
document.addEventListener("scroll", markHeading, {passive: true});
markHeading();
for (const table of document.querySelectorAll("table")) {
  const wrapper = document.createElement("div");
  wrapper.className = "table-wrap";
  wrapper.tabIndex = 0;
  table.replaceWith(wrapper);
  wrapper.append(table);
}
for (const pre of document.querySelectorAll("pre")) {
  pre.tabIndex = 0;
  if (!navigator.clipboard || !pre.querySelector(".language-python, .language-sh, .language-json")) continue;
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "copy";
  copy.textContent = "Copy";
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(pre.querySelector("code").textContent);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Select code to copy";
    }
    setTimeout(() => { copy.textContent = "Copy"; }, 1800);
  });
  const bar = document.createElement("div");
  bar.className = "code-bar";
  bar.textContent = pre.querySelector("code").className.replace("language-", "");
  bar.append(copy);
  pre.before(bar);
}
