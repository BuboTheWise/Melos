/**
 * Hermes Desktop persistent Music Library tab (FR-11).
 * Read-only view over local Melos renders, QA metadata, and provenance status.
 */

export function renderMusicLibrary(container, items = [], onSelect = null) {
  const root = document.createElement("div");
  root.className = "melos-library";

  const heading = document.createElement("h2");
  heading.textContent = `Melos Music Library (${items.length})`;
  root.appendChild(heading);

  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "melos-empty";
    empty.textContent = "No verified local renders found yet.";
    root.appendChild(empty);
    container.appendChild(root);
    return root;
  }

  const list = document.createElement("ul");
  list.className = "melos-library-list";
  items.forEach((item) => {
    const li = document.createElement("li");
    li.className = "melos-library-item";
    const prov = item.provenance_ok ? "Verified" : "Unverified";
    li.textContent = `${item.track} (${item.version || "v1"}) — QA: ${item.qa_status} · Provenance: ${prov}`;
    if (typeof onSelect === "function") {
      li.addEventListener("click", () => onSelect(item));
    }
    list.appendChild(li);
  });
  root.appendChild(list);
  container.appendChild(root);
  return root;
}
