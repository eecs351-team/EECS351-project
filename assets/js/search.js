"use strict";
(() => {
  const form = document.querySelector("[data-search]");
  if (!form) return;
  const input = form.querySelector("input");
  const status = document.getElementById("search-status");
  const results = document.getElementById("search-results");
  let documents;
  const normalize = text => text.toLocaleLowerCase().normalize("NFKC");
  function render() {
    const query = normalize(input.value.trim());
    results.replaceChildren();
    if (!query) { status.textContent = "Browse all documentation below, or enter a search term."; return; }
    const words = query.split(/\s+/);
    const matches = documents.filter(doc => words.every(word => doc.searchText.includes(word)))
      .sort((a, b) => Number(normalize(b.title).includes(query)) - Number(normalize(a.title).includes(query)));
    status.textContent = `${matches.length} ${matches.length === 1 ? "document" : "documents"} found for “${input.value.trim()}”.`;
    matches.forEach(doc => {
      const item = document.createElement("article"); item.className = "search-result";
      const heading = document.createElement("h3");
      const link = document.createElement("a"); link.href = doc.url; link.textContent = doc.title;
      heading.append(link);
      const excerpt = document.createElement("p");
      const at = Math.max(0, normalize(doc.text).indexOf(words[0]) - 70);
      excerpt.textContent = (at ? "…" : "") + doc.text.slice(at, at + 240) + (doc.text.length > at + 240 ? "…" : "");
      item.append(heading, excerpt); results.append(item);
    });
  }
  fetch(form.dataset.index).then(response => {
    if (!response.ok) throw new Error("Search index unavailable");
    return response.json();
  }).then(data => {
    const prefix = new URL(form.dataset.index, location.href).pathname.replace(/assets\/search-index\.json$/, "");
    if (!Array.isArray(data) || data.some(doc => typeof doc.title !== "string" || typeof doc.text !== "string" || typeof doc.url !== "string" || !doc.url.startsWith(prefix))) throw new Error("Invalid search index");
    documents = data.map(doc => ({...doc, searchText: normalize(doc.title + " " + doc.text)}));
    form.hidden = false;
    input.value = new URL(location.href).searchParams.get("q") || "";
    form.addEventListener("submit", event => { event.preventDefault(); render(); });
    input.addEventListener("input", render);
    render();
  }).catch(() => { status.textContent = "Search is unavailable. Use the complete documentation index below."; });
})();
