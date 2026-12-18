(function () {
  "use strict";
  const input = document.getElementById("api-search");
  const count = document.getElementById("api-count");
  const empty = document.getElementById("api-empty");
  if (!input) return;
  const items = Array.from(document.querySelectorAll(".api-item"));
  const pkgs = Array.from(document.querySelectorAll(".api-pkg"));
  const total = items.length;
  const lang = () => (document.documentElement.lang || "en").toLowerCase().indexOf("zh") === 0;
  const fmt = (n) => (lang() ? "匹配 " + n + " / 共 " + total + " 条" : n + " of " + total + " entries");

  const applyFilter = () => {
    const q = input.value.trim().toLowerCase();
    let visible = 0;
    pkgs.forEach((pkg) => {
      const pkgMatch = !q || (pkg.dataset.search || "").indexOf(q) !== -1;
      let shown = 0;
      pkg.querySelectorAll(".api-item").forEach((item) => {
        const hit = !q || pkgMatch || (item.dataset.search || "").indexOf(q) !== -1;
        item.hidden = !hit;
        if (hit) shown += 1;
      });
      pkg.querySelectorAll(".api-group").forEach((group) => {
        const any = Array.from(group.querySelectorAll(".api-item")).some((el) => !el.hidden);
        group.hidden = !any;
        group.style.display = any ? "" : "none";
      });
      pkg.hidden = shown === 0;
      pkg.style.display = shown === 0 ? "none" : "";
      visible += shown;
    });
    if (count) count.textContent = q ? fmt(visible) : (lang() ? "全部 " + total + " 条" : "All " + total + " entries");
    if (empty) empty.style.display = visible === 0 ? "block" : "none";
  };
  input.addEventListener("input", applyFilter);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      input.value = "";
      applyFilter();
      input.blur();
    }
  });
  document.addEventListener("moontile:lang", applyFilter);
  applyFilter();

  const links = Array.from(document.querySelectorAll(".api-side a[data-pkg-link]"));
  if (window.IntersectionObserver && pkgs.length) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const key = entry.target.id.replace("pkg-", "");
        links.forEach((a) => a.classList.toggle("active", a.getAttribute("data-pkg-link") === key));
      });
    }, { rootMargin: "-18% 0px -72% 0px", threshold: 0 });
    pkgs.forEach((pkg) => observer.observe(pkg));
  }
})();
