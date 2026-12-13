(() => {
  const article = document.querySelector("#post-article");
  const header = document.querySelector(".bar-header");
  const details = article.querySelector(".toc-mobile details");
  const headings = [...article.querySelectorAll("h1[id], h2[id], h3[id], h4[id], h5[id], h6[id]")];
  const links = [...article.querySelectorAll("nav a[href^='#']")];
  const bar = document.querySelector(".time-bar");
  const next = document.querySelector(".recommendation");

  for (const block of article.querySelectorAll("pre")) {
    const button = document.createElement("button");
    const text = (block.querySelector("code") || block).textContent;
    button.className = "copy-button";
    button.textContent = "Copy";
    button.setAttribute("aria-label", "코드 복사");
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text);
        button.textContent = "Copied!";
        button.classList.add("copied");
      } catch {
        button.textContent = "Failed";
      }
      setTimeout(() => {
        button.textContent = "Copy";
        button.classList.remove("copied");
      }, 2000);
    });
    block.append(button);
  }

  for (const heading of headings) {
    const anchor = document.createElement("a");
    anchor.className = "anchor";
    anchor.href = "#" + heading.id;
    anchor.setAttribute("aria-label", "이 단락 링크");
    anchor.innerHTML = '<img src="/assets/img/link-symbol.svg" alt="">';
    heading.prepend(anchor);
  }

  function updateOffset() {
    document.documentElement.style.scrollPaddingTop = header.offsetHeight + 10 + "px";
  }
  updateOffset();
  new ResizeObserver(updateOffset).observe(header);
  details?.addEventListener("click", event => {
    if (event.target.closest("a")) details.open = false;
  });
  next?.querySelector("button").addEventListener("click", () => window.scrollTo({ top: 0 }));

  function clock(seconds) {
    return [Math.floor(seconds / 60), seconds % 60].map(value => String(value).padStart(2, "0")).join(":");
  }

  let active;
  let lastY = window.scrollY;
  function updateReading() {
    const threshold = header.offsetHeight + 30;
    const current = headings.findLastIndex(h => h.getBoundingClientRect().top <= threshold);
    const rect = article.getBoundingClientRect();
    if (active !== current) {
      active = current;
      const read = new Set(headings.slice(0, current).map(h => h.id));
      for (const link of links) {
        const id = link.getAttribute("href").slice(1);
        link.classList.toggle("active", id === headings[current]?.id);
        link.classList.toggle("read", current >= 0 && read.has(id));
      }
    }
    if (!bar) return;
    const progress = Math.min(1, Math.max(0, -rect.top / Math.max(1, rect.height - innerHeight)));
    const total = Number(bar.dataset.minutes) * 60;
    const elapsed = Math.floor(progress * total);
    bar.style.bottom = window.scrollY > lastY && progress < 1 ? "0" : "-100%";
    bar.querySelector(".completed").style.width = progress * 100 + "%";
    bar.querySelector(".remaining").style.width = (1 - progress) * 100 + "%";
    bar.querySelector(".time-completed").textContent = clock(elapsed);
    bar.querySelector(".time-remaining").textContent = clock(total - elapsed);
    if (next) next.style.bottom = rect.bottom <= threshold ? "0" : "-100%";
    lastY = window.scrollY;
  }

  updateReading();
  window.addEventListener("scroll", updateReading, { passive: true });
  window.addEventListener("resize", updateReading);
})();
