"use strict";
(() => {
  const button = document.querySelector(".menu-toggle");
  const navigation = document.querySelector(".research-navigation");
  if (!button || !navigation) return;
  button.hidden = false;
  navigation.classList.add("enhanced");
  const close = () => { button.setAttribute("aria-expanded", "false"); navigation.classList.remove("is-open"); };
  button.addEventListener("click", () => {
    const open = button.getAttribute("aria-expanded") !== "true";
    button.setAttribute("aria-expanded", String(open));
    navigation.classList.toggle("is-open", open);
  });
  navigation.addEventListener("click", event => { if (event.target.closest("a")) close(); });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && button.getAttribute("aria-expanded") === "true") { close(); button.focus(); }
  });
  document.addEventListener("click", event => { if (!event.target.closest(".research-header")) close(); });
  window.matchMedia("(min-width: 64rem)").addEventListener("change", close);
})();
