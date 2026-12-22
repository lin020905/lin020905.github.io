/* Client-side navigation for the valley layout: swaps the terminal card in
 * place so the WebGL valley (hour, butterflies, pointer field, time) keeps
 * running between pages instead of restarting on every full page load. */
(function () {
  "use strict";
  var hero = document.querySelector(".site-hero[data-valley]");
  if (!hero || typeof fetch !== "function" || !window.history || !history.pushState) return;

  var card = hero.querySelector(".hero-card");
  var contentEl = hero.querySelector(".hero-content");
  var promptEl = hero.querySelector(".hero-prompt");
  var pathEl = hero.querySelector(".hero-card-path");
  var footerEl = hero.querySelector("footer");
  var navLinks = Array.prototype.slice.call(hero.querySelectorAll(".menu a"));
  var cache = new Map();
  var busy = false;

  // Card-level action rows only (a page may also render .hero-card-actions inside its content).
  function outsideActions(root) {
    var all = root.querySelectorAll(".hero-card-actions");
    for (var i = 0; i < all.length; i++) {
      if (!all[i].closest(".hero-content")) return all[i];
    }
    return null;
  }

  function extract(html) {
    var doc = new DOMParser().parseFromString(html, "text/html");
    var nextContent = doc.querySelector(".hero-content");
    if (!nextContent || !doc.querySelector(".site-hero[data-valley]")) return null;
    var nextPrompt = doc.querySelector(".hero-prompt");
    var nextPath = doc.querySelector(".hero-card-path");
    var nextActions = outsideActions(doc);
    var nextHero = doc.querySelector(".site-hero[data-valley]");
    var nextOverlay = nextHero.querySelector(".hero-overlay");
    var nextCard = nextHero.querySelector(".hero-card");
    var nextFooter = doc.querySelector(".site-hero footer");
    var desc = doc.querySelector('meta[name="description"]');
    return {
      title: doc.title,
      titleZh: doc.body.getAttribute("data-title-zh"),
      titleEn: doc.body.getAttribute("data-title-en"),
      description: desc ? desc.getAttribute("content") : null,
      path: nextPath ? nextPath.textContent : "",
      prompt: nextPrompt ? nextPrompt.innerHTML : "",
      content: nextContent.innerHTML,
      actions: nextActions ? nextActions.outerHTML : "",
      footer: nextFooter ? nextFooter.innerHTML : "",
      heroClass: nextHero.className,
      overlayClass: nextOverlay ? nextOverlay.className : "",
      cardClass: nextCard ? nextCard.className : "",
    };
  }

  function getPage(url) {
    if (cache.has(url)) return Promise.resolve(cache.get(url));
    return fetch(url, { credentials: "same-origin" })
      .then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.text();
      })
      .then(function (html) {
        var data = extract(html);
        if (!data) throw new Error("not a valley page");
        cache.set(url, data);
        return data;
      });
  }

  function setActive(pathname) {
    navLinks.forEach(function (a) {
      var path = (a.getAttribute("href") || "").split("#")[0].split("?")[0];
      if (path === pathname) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  }

  function titleFor(data) {
    var lang = (document.documentElement.lang || "").toLowerCase();
    if (lang.indexOf("en") === 0) return data.titleEn || data.title;
    if (lang.indexOf("zh") === 0) return data.titleZh || data.title;
    return data.title;
  }

  function apply(data, pathname) {
    // Sync the shell classes too: the home hero anchors the valley to its own
    // box, while inner pages pin it to the viewport behind the scrolling card.
    var overlayEl = hero.querySelector(".hero-overlay");
    if (data.heroClass) hero.className = data.heroClass + (hero.classList.contains("is-navigating") ? " is-navigating" : "");
    if (overlayEl && data.overlayClass) overlayEl.className = data.overlayClass;
    if (card && data.cardClass) card.className = data.cardClass;
    document.title = titleFor(data);
    if (data.titleZh) document.body.setAttribute("data-title-zh", data.titleZh);
    else document.body.removeAttribute("data-title-zh");
    if (data.titleEn) document.body.setAttribute("data-title-en", data.titleEn);
    else document.body.removeAttribute("data-title-en");
    if (data.description) {
      var meta = document.querySelector('meta[name="description"]');
      if (meta) meta.setAttribute("content", data.description);
    }
    if (pathEl) pathEl.textContent = data.path;
    if (promptEl) promptEl.innerHTML = data.prompt;
    if (contentEl) contentEl.innerHTML = data.content;
    var oldActions = outsideActions(card);
    if (oldActions) oldActions.remove();
    if (data.actions && contentEl) contentEl.insertAdjacentHTML("afterend", data.actions);
    if (footerEl) footerEl.innerHTML = data.footer;
    setActive(pathname);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  }

  function navigate(url, push) {
    if (busy) return;
    busy = true;
    var pathname = url.split("#")[0].split("?")[0];
    hero.classList.add("is-navigating");
    getPage(url)
      .then(function (data) {
        if (push) history.pushState(null, "", url);
        apply(data, pathname);
        var hash = url.indexOf("#") >= 0 ? url.slice(url.indexOf("#")) : "";
        requestAnimationFrame(function () {
          hero.classList.remove("is-navigating");
          if (hash) {
            var target = document.getElementById(decodeURIComponent(hash.slice(1)));
            if (target) target.scrollIntoView({ block: "start" });
          } else {
            window.scrollTo(0, 0);
          }
          busy = false;
        });
      })
      .catch(function () {
        // Unknown route or fetch blocked: fall back to a normal page load.
        window.location.href = url;
      });
  }

  document.addEventListener("click", function (event) {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    var a = event.target && event.target.closest ? event.target.closest("a") : null;
    if (!a || a.target || a.hasAttribute("download")) return;
    var raw = a.getAttribute("href") || "";
    if (!raw || raw.charAt(0) === "#" || /^(mailto:|tel:|javascript:)/i.test(raw)) return;
    var url;
    try {
      url = new URL(a.href, location.href);
    } catch (e) {
      return;
    }
    if (url.origin !== location.origin) return;
    if (url.pathname === location.pathname && url.search === location.search) {
      if (url.hash) return;
      event.preventDefault();
      return;
    }
    event.preventDefault();
    navigate(url.pathname + url.search + url.hash, true);
  });

  window.addEventListener("popstate", function () {
    navigate(location.pathname + location.search + location.hash, false);
  });
})();
