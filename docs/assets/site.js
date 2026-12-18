(function () {
  "use strict";

  const root = document.documentElement;
  const head = document.querySelector(".site-head");
  const LS_THEME = "moontile:theme";
  const LS_TZ = "moontile:tz";
  const LS_LANG = "moontile:lang";
  const EGG_KEY = "moontile:egg";
  const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  const store = {
    get(key) {
      try { return sessionStorage.getItem(key); } catch (err) { return null; }
    },
    set(key, value) {
      try { sessionStorage.setItem(key, value); } catch (err) { /* storage may be blocked */ }
    },
  };

  /* ---------- rare editions: rolled once per session, never user-selectable ---------- */
  const EGGS = ["mono", "warm", "gray", "pixel", "neo"];
  const rollEgg = () => {
    const r = Math.random() * 100;
    if (r < 5) return "pixel";
    if (r < 10) return "neo";
    if (r < 15) return "warm";
    if (r < 22) return "gray";
    return "mono";
  };
  let egg = store.get(EGG_KEY);
  if (!egg || EGGS.indexOf(egg) === -1) {
    egg = rollEgg();
    store.set(EGG_KEY, egg);
  }
  root.setAttribute("data-egg", egg);

  /* ---------- page scroll progress thumb (overlay, no layout shift) ---------- */
  const pagebar = document.createElement("div");
  pagebar.className = "pagebar";
  pagebar.setAttribute("aria-hidden", "true");
  const pageThumb = document.createElement("div");
  pageThumb.className = "pagebar__thumb";
  pagebar.appendChild(pageThumb);
  document.body.appendChild(pagebar);
  let dragState = null;
  const pageMetrics = () => {
    const doc = document.documentElement;
    const view = window.innerHeight;
    const scrollH = Math.max(doc.scrollHeight, document.body ? document.body.scrollHeight : 0);
    const max = Math.max(0, scrollH - view);
    const track = Math.max(0, view - 16);
    const thumbH = Math.max(36, Math.min(track, track * (view / Math.max(view, scrollH))));
    return { max, track, thumbH, y: window.scrollY || window.pageYOffset || 0 };
  };
  const updatePagebar = () => {
    const m = pageMetrics();
    if (m.max <= 1 || m.track <= m.thumbH) {
      pagebar.classList.remove("is-visible");
      return;
    }
    const offset = 8 + (Math.min(m.y, m.max) / m.max) * (m.track - m.thumbH);
    pageThumb.style.height = m.thumbH + "px";
    pageThumb.style.transform = "translateY(" + offset.toFixed(2) + "px)";
    pagebar.classList.toggle("is-visible", m.y > 2);
  };
  const markScroll = () => {
    const y = window.scrollY || window.pageYOffset || 0;
    root.classList.toggle("at-top", y <= 2);
    if (head) head.classList.toggle("is-stuck", y > 26);
    updatePagebar();
  };
  window.addEventListener("scroll", markScroll, { passive: true });
  window.addEventListener("resize", markScroll, { passive: true });
  window.addEventListener("load", markScroll, { passive: true });
  if (window.ResizeObserver) {
    const observer = new ResizeObserver(updatePagebar);
    observer.observe(document.body);
  }
  pageThumb.addEventListener("pointerdown", (event) => {
    const m = pageMetrics();
    if (m.max <= 1 || m.track <= m.thumbH) return;
    dragState = {
      pointerId: event.pointerId,
      startY: event.clientY,
      startScroll: m.y,
      ratio: m.max / (m.track - m.thumbH),
    };
    pageThumb.setPointerCapture(event.pointerId);
    pageThumb.classList.add("is-dragging");
    event.preventDefault();
  });
  pageThumb.addEventListener("pointermove", (event) => {
    if (!dragState || event.pointerId !== dragState.pointerId) return;
    const m = pageMetrics();
    const next = dragState.startScroll + (event.clientY - dragState.startY) * dragState.ratio;
    window.scrollTo(0, Math.max(0, Math.min(m.max, next)));
  });
  const endDrag = (event) => {
    if (!dragState || event.pointerId !== dragState.pointerId) return;
    dragState = null;
    pageThumb.classList.remove("is-dragging");
  };
  pageThumb.addEventListener("pointerup", endDrag);
  pageThumb.addEventListener("pointercancel", endDrag);
  markScroll();

  /* ---------- guard selection and drag outside inputs / code ---------- */
  document.addEventListener("dragstart", (event) => {
    const target = event.target;
    if (target && target.closest && target.closest("img, svg, canvas, a")) {
      event.preventDefault();
    }
  });
  document.addEventListener("keydown", (event) => {
    const isSelectAll = (event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === "a";
    if (!isSelectAll) return;
    const active = document.activeElement;
    const tag = active && active.tagName ? active.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea") return;
    const insidePre = active && active.closest ? active.closest("pre") : null;
    if (insidePre) {
      const range = document.createRange();
      range.selectNodeContents(insidePre);
      const selection = window.getSelection();
      if (selection) {
        selection.removeAllRanges();
        selection.addRange(range);
      }
      event.preventDefault();
      return;
    }
    event.preventDefault();
  });

  /* ---------- copy buttons ---------- */
  document.querySelectorAll("[data-copy-target]").forEach((button) => {
    button.addEventListener("click", async () => {
      const target = document.querySelector(button.getAttribute("data-copy-target"));
      if (!target) return;
      const text = target.innerText;
      let ok = false;
      try {
        await navigator.clipboard.writeText(text);
        ok = true;
      } catch (err) {
        const area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        try { ok = document.execCommand("copy"); } catch (copyErr) { ok = false; }
        area.remove();
      }
      const old = button.textContent;
      button.textContent = ok ? "Copied" : "Select code";
      window.setTimeout(() => { button.textContent = old; }, 1400);
    });
  });

  /* ---------- light MoonBit highlighting for static listings ---------- */
  const KEYWORDS = "let|fn|pub|priv|test|if|else|for|in|match|guard|try|catch|raise|type|struct|enum|trait|impl|return|true|false|async|mut|extern|suberror|using";
  const TOKEN = new RegExp("(\\/\\/[^\\n]*)|(\"(?:\\\\.|[^\"\\\\])*\")|\\b(" + KEYWORDS + ")\\b|\\b(\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)\\b", "g");
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  document.querySelectorAll("pre.code[data-lang='mbt']").forEach((pre) => {
    if (pre.dataset.highlighted === "1") return;
    const source = pre.textContent;
    let out = "";
    let last = 0;
    TOKEN.lastIndex = 0;
    let m;
    while ((m = TOKEN.exec(source)) !== null) {
      if (m.index > last) out += esc(source.slice(last, m.index));
      if (m[1]) out += '<span class="com">' + esc(m[1]) + "</span>";
      else if (m[2]) out += '<span class="str">' + esc(m[2]) + "</span>";
      else if (m[3]) out += '<span class="kw">' + esc(m[3]) + "</span>";
      else out += '<span class="num">' + esc(m[4]) + "</span>";
      last = m.index + m[0].length;
    }
    if (last < source.length) out += esc(source.slice(last));
    pre.innerHTML = out;
    pre.dataset.highlighted = "1";
  });

  /* ---------- language ---------- */
  const zhPattern = /^zh/i;
  const detectLang = () => {
    const saved = store.get(LS_LANG);
    if (saved === "zh" || saved === "en") return saved;
    const list = navigator.languages && navigator.languages.length ? navigator.languages : [navigator.language || "en"];
    return zhPattern.test(list[0] || "en") ? "zh" : "en";
  };
  const langButtons = Array.from(document.querySelectorAll("[data-lang-set]"));
  let currentLang = "en";
  const applyLang = (lang) => {
    currentLang = lang;
    root.setAttribute("lang", lang === "zh" ? "zh-CN" : "en");
    document.querySelectorAll("[data-zh]").forEach((el) => {
      if (!("en" in el.dataset)) el.dataset.en = el.innerHTML;
      el.innerHTML = lang === "zh" ? el.dataset.zh : el.dataset.en;
    });
    const attrs = [
      ["placeholder", "zh-placeholder"],
      ["title", "zh-title"],
      ["aria-label", "zh-aria-label"],
    ];
    attrs.forEach(([attr, dataAttr]) => {
      const camel = "en" + attr.split("-").map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join("");
      document.querySelectorAll("[" + dataAttr + "]").forEach((el) => {
        if (!(camel in el.dataset)) el.dataset[camel] = el.getAttribute(attr) || "";
        el.setAttribute(attr, lang === "zh" ? el.getAttribute(dataAttr) : el.dataset[camel]);
      });
    });
    langButtons.forEach((btn) => btn.setAttribute("aria-pressed", String(btn.getAttribute("data-lang-set") === lang)));
    document.dispatchEvent(new CustomEvent("moontile:lang", { detail: { lang } }));
  };
  langButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const lang = btn.getAttribute("data-lang-set");
      store.set(LS_LANG, lang);
      applyLang(lang);
    });
  });
  applyLang(detectLang());

  /* ---------- theme: system / light / dark / scheduled ---------- */
  const isScheduledDark = (tz) => {
    try {
      const parts = new Intl.DateTimeFormat("en-GB", { timeZone: tz, hour: "2-digit", hour12: false }).formatToParts(new Date());
      const hour = Number((parts.find((p) => p.type === "hour") || {}).value || "12");
      return hour < 7 || hour >= 19;
    } catch (err) {
      const hour = new Date().getHours();
      return hour < 7 || hour >= 19;
    }
  };
  const defaultZone = () => {
    try { return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"; } catch (err) { return "UTC"; }
  };
  const state = {
    theme: store.get(LS_THEME) || "system",
    tz: store.get(LS_TZ) || defaultZone(),
  };
  if (!["system", "light", "dark", "scheduled"].includes(state.theme)) state.theme = "system";
  const themeButtons = Array.from(document.querySelectorAll("[data-theme-opt]"));
  const themeButton = document.getElementById("theme-button");
  const themeLabel = themeButton ? themeButton.querySelector(".toolbtn__label") : null;
  if (themeButton && !themeButton.querySelector(".toolbtn__label") && !themeButton.getAttribute("aria-label")) {
    themeButton.setAttribute("aria-label", "Reading mode");
  }
  let scheduledTimer = 0;
  const resolveTheme = () => {
    if (state.theme === "light") return "light";
    if (state.theme === "dark") return "dark";
    if (state.theme === "scheduled") return isScheduledDark(state.tz) ? "dark" : "light";
    return media && media.matches ? "dark" : "light";
  };
  const labelFor = (name) => {
    const zh = currentLang === "zh";
    return {
      system: zh ? "跟随系统" : "Follow system",
      light: zh ? "日间纸本" : "Light paper",
      dark: zh ? "夜间纸本" : "Dark paper",
      scheduled: zh ? "时段" : "Scheduled",
    }[name] || name;
  };
  const applyTheme = () => {
    const resolved = resolveTheme();
    root.setAttribute("data-theme", resolved);
    root.style.colorScheme = resolved;
    themeButtons.forEach((btn) => {
      btn.setAttribute("aria-checked", String(btn.getAttribute("data-theme-opt") === state.theme));
    });
    if (themeLabel) themeLabel.textContent = labelFor(state.theme);
    window.clearInterval(scheduledTimer);
    if (state.theme === "scheduled") {
      scheduledTimer = window.setInterval(() => {
        if (state.theme === "scheduled") {
          const resolvedNow = resolveTheme();
          if (root.getAttribute("data-theme") !== resolvedNow) applyTheme();
        }
      }, 30000);
    }
  };
  themeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.theme = btn.getAttribute("data-theme-opt");
      store.set(LS_THEME, state.theme);
      applyTheme();
    });
  });
  if (media && media.addEventListener) media.addEventListener("change", applyTheme);
  if (media && media.addListener) media.addListener(applyTheme);
  document.addEventListener("moontile:lang", () => applyTheme());

  /* popover */
  const themePanel = document.getElementById("theme-panel");
  const closePanel = () => {
    if (!themePanel || !themeButton) return;
    themePanel.hidden = true;
    themeButton.setAttribute("aria-expanded", "false");
  };
  if (themePanel && themeButton) {
    themeButton.addEventListener("click", (event) => {
      event.stopPropagation();
      const opening = themePanel.hidden;
      themePanel.hidden = !opening;
      themeButton.setAttribute("aria-expanded", String(opening));
      if (opening) {
        const input = document.getElementById("tz-input");
        if (input) input.value = state.tz;
      }
    });
    themePanel.addEventListener("click", (event) => event.stopPropagation());
    document.addEventListener("click", closePanel);
    document.addEventListener("keydown", (event) => { if (event.key === "Escape") closePanel(); });
  }

  /* custom time zone combobox */
  const tzInput = document.getElementById("tz-input");
  const tzList = document.getElementById("tz-list");
  let allZones = [];
  const zoneList = () => {
    if (allZones.length) return allZones;
    let zones = [];
    try {
      if (typeof Intl.supportedValuesOf === "function") zones = Intl.supportedValuesOf("timeZone");
    } catch (err) { zones = []; }
    if (!zones.length) {
      zones = ["UTC", "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles", "Europe/London", "Europe/Paris", "Europe/Berlin", "Asia/Shanghai", "Asia/Tokyo", "Asia/Singapore", "Australia/Sydney", "Pacific/Auckland"];
    }
    if (zones.indexOf(state.tz) === -1) zones = [state.tz].concat(zones);
    allZones = zones;
    return allZones;
  };
  const renderZones = (query) => {
    if (!tzList) return;
    const needle = (query || "").trim().toLowerCase();
    const zones = zoneList().filter((z) => !needle || z.toLowerCase().includes(needle));
    tzList.innerHTML = "";
    zones.slice(0, 400).forEach((zone) => {
      const li = document.createElement("li");
      li.setAttribute("role", "option");
      li.setAttribute("data-zone", zone);
      li.textContent = zone;
      li.setAttribute("aria-selected", String(zone === state.tz));
      tzList.appendChild(li);
    });
    if (!zones.length) {
      const li = document.createElement("li");
      li.textContent = "No matching IANA zone";
      tzList.appendChild(li);
    }
  };
  if (tzInput && tzList) {
    const openZones = () => {
      renderZones(tzInput.value === state.tz ? "" : tzInput.value);
      tzList.classList.add("open");
    };
    const revealZones = () => {
      tzInput.select();
      openZones();
    };
    tzInput.addEventListener("focus", revealZones);
    tzInput.addEventListener("click", revealZones);
    tzInput.addEventListener("input", openZones);
    tzInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        const first = tzList.querySelector("li[data-zone]");
        if (first) {
          state.tz = first.getAttribute("data-zone");
          store.set(LS_TZ, state.tz);
          tzInput.value = state.tz;
          tzList.classList.remove("open");
          applyTheme();
          event.preventDefault();
        }
      }
      if (event.key === "Escape") {
        tzList.classList.remove("open");
        tzInput.blur();
      }
    });
    tzList.addEventListener("mousedown", (event) => {
      const li = event.target.closest("li[data-zone]");
      if (!li) return;
      event.preventDefault();
      state.tz = li.getAttribute("data-zone");
      store.set(LS_TZ, state.tz);
      tzInput.value = state.tz;
      tzList.classList.remove("open");
      applyTheme();
    });
    tzInput.addEventListener("blur", () => {
      window.setTimeout(() => {
        if (!tzList.contains(document.activeElement)) {
          if (zoneList().indexOf(tzInput.value) !== -1) {
            state.tz = tzInput.value;
            store.set(LS_TZ, state.tz);
            applyTheme();
          } else {
            tzInput.value = state.tz;
          }
          tzList.classList.remove("open");
        }
      }, 120);
    });
  }
  applyTheme();

  /* ---------- guide table of contents active section ---------- */
  const tocLinks = Array.from(document.querySelectorAll(".toc a[href^='#']"));
  if (tocLinks.length) {
    const targets = tocLinks.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
    if (window.IntersectionObserver && targets.length) {
      const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + entry.target.id));
        });
      }, { rootMargin: "-20% 0px -70% 0px", threshold: 0 });
      targets.forEach((t) => observer.observe(t));
    }
  }
})();
