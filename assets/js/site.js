(() => {
  const menu = document.querySelector("#menu");
  const sidebar = document.querySelector("#sidebar");
  const mask = document.querySelector("#mask");
  const search = document.querySelector("#search");
  const panel = document.querySelector("#search-panel");
  const input = panel.querySelector("input");
  const results = panel.querySelector("ul");
  let index;

  function setMenu(open) {
    sidebar.inert = !open;
    menu.setAttribute("aria-expanded", open);
    sidebar.classList.toggle("open", open);
    mask.classList.toggle("show", open);
    document.body.classList.toggle("push-menu-to-right", open);
    (open ? sidebar.querySelector("a") : menu).focus({ preventScroll: true });
  }

  function render(posts) {
    const query = input.value.trim().toLowerCase();
    results.replaceChildren();
    if (!query) return;

    for (const post of posts) {
      const fields = [post.title, post.categories, post.url, post.date, ...post.tags];
      if (!fields.some(field => field?.toLowerCase().includes(query))) continue;
      const item = document.createElement("li");
      const link = document.createElement("a");
      const category = document.createElement("span");
      const date = document.createElement("span");
      category.className = "entry-category";
      category.textContent = post.categories;
      date.className = "entry-date";
      date.textContent = post.date;
      link.href = post.url;
      link.append(category, post.title, date);
      item.append(link);
      results.append(item);
    }
    if (!results.childElementCount) results.textContent = "검색 결과가 없습니다.";
  }

  function loadIndex() {
    if (index) return;
    results.textContent = "검색 목록을 불러오는 중입니다.";
    index = fetch(input.dataset.index)
      .then(response => {
        if (!response.ok) throw Error(response.status);
        return response.json();
      })
      .then(posts => {
        input.oninput = () => render(posts);
        render(posts);
      })
      .catch(() => {
        index = null;
        results.textContent = "검색 목록을 불러오지 못했습니다. 검색창을 다시 열어 주세요.";
      });
  }

  function setSearch(open) {
    panel.hidden = !open;
    search.setAttribute("aria-expanded", open);
    document.body.classList.toggle("search-overlay", open);
    (open ? input : search).focus({ preventScroll: true });
    if (open) loadIndex();
  }

  menu.addEventListener("click", () => setMenu(sidebar.inert));
  mask.addEventListener("click", () => setMenu(false));
  search.addEventListener("click", () => setSearch(true));
  panel.querySelector("button").addEventListener("click", () => setSearch(false));
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape") return;
    if (!panel.hidden) setSearch(false);
    else if (!sidebar.inert) setMenu(false);
  });

  function updateHeader() {
    document.body.classList.toggle("light", window.scrollY > 0);
  }
  window.addEventListener("scroll", updateHeader, { passive: true });
  updateHeader();

  for (const image of document.querySelectorAll(".cover img, .post-preview img")) {
    const hideCover = () => { image.parentElement.hidden = true; };
    if (image.complete && !image.naturalWidth) hideCover();
    else image.addEventListener("error", hideCover, { once: true });
  }

  for (const link of document.links) {
    if (link.hostname && link.hostname !== location.hostname) {
      link.target = "_blank";
      link.relList.add("noopener");
    }
  }
})();
