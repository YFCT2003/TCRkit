// Reuse the exact embedded files, including the full UMAPs.
for (const link of document.querySelectorAll("figure [download]")) {
  link.href = link.closest("figure").querySelector("img").src;
  link.hidden = false;
}

const selector = document.querySelector("#split");
function showSplit(value) {
  for (const row of document.querySelectorAll("[data-split]")) {
    row.hidden = Boolean(value) && row.dataset.split !== value;
  }
}
selector?.addEventListener("change", () => showSplit(selector.value));
document.querySelector("#print").addEventListener("click", () => window.print());
document.querySelector(".tools").hidden = false;

// Include all tables for both the button and the browser's Print command.
let closedTables;
window.addEventListener("beforeprint", () => {
  showSplit("");
  closedTables = document.querySelectorAll("details:not([open])");
  for (const table of closedTables) table.open = true;
});
window.addEventListener("afterprint", () => {
  for (const table of closedTables) table.open = false;
  showSplit(selector?.value);
});
