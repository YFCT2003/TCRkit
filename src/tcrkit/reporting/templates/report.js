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
const menu = document.querySelector("#menu");
const nav = document.querySelector("#toc");
for (const control of document.querySelectorAll(".tools [hidden]")) control.hidden = false;
function toggleMenu(open) {
  menu.setAttribute("aria-expanded", open);
}
menu.addEventListener("click", () => toggleMenu(menu.getAttribute("aria-expanded") !== "true"));
document.addEventListener("click", event => {
  if (!event.target.closest("#menu")) toggleMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    toggleMenu(false);
    menu.focus();
  }
});

// Follow the visible section, including when the final heading cannot reach the top.
const links = [...nav.querySelectorAll("a")];
const sections = links.map(link => document.getElementById(link.hash.slice(1)));
function markSection() {
  const line = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) + 24;
  let index = sections.findLastIndex(section => section.getBoundingClientRect().top <= line);
  if (scrollY + innerHeight >= document.documentElement.scrollHeight - 1) {
    index = sections.length - 1;
  }
  for (const [i, link] of links.entries()) {
    if (i === index) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", markSection);
window.addEventListener("resize", markSection);
window.addEventListener("load", markSection);
markSection();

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
