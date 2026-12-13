import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import puppeteer from "puppeteer";
import sharp from "sharp";

const root = resolve("_site");
const origin = "https://pyy0715.github.io";
const read = file => readFileSync(join(root, file), "utf8");
const posts = JSON.parse(read("search.json"));
const files = readdirSync(root, { recursive: true });
const images = files.filter(f => /\.(png|jpe?g|webp|gif)$/i.test(f));

assert(posts.length > 0);
const loadsMath = path => /<script\b[^>]*src="[^"]*mathjax/i.test(read(path + "/index.html"));
assert(!loadsMath("Decorator"), "Non-math post loads MathJax");
assert(!loadsMath("eks_week1"), "Shell commands alone should not load MathJax");
assert(loadsMath("sparse-computation-memory-management-on-llm-inference"), "Math post needs MathJax");
assert(read("index.html").includes(`rel="canonical" href="${origin}/"`), "Incorrect canonical URL");
assert(!files.some(f => /^(admin|scripts|src)\//.test(f)), "Development files were published");
for (const file of images) await sharp(join(root, file)).stats();
console.log(`Decoded ${images.length} images`);

const chrome = process.platform === "darwin" ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "/usr/bin/google-chrome";
const browser = await puppeteer.launch({
  executablePath: process.env.PUPPETEER_EXECUTABLE_PATH || (existsSync(chrome) ? chrome : undefined),
  pipe: true,
});
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(5000);
  const errors = [];
  let requests = 0;
  const types = { ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript",
    ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png" };
  await page.setRequestInterception(true);
  page.on("pageerror", e => errors.push(e.message));
  page.on("request", req => {
    const url = new URL(req.url());
    if (url.origin !== origin) return req.abort();
    if (url.pathname === "/search.json") requests++;
    const name = decodeURIComponent(url.pathname);
    const file = join(root, name, name.endsWith("/") ? "index.html" : "");
    if (!file.startsWith(root + "/") || !existsSync(file)) {
      errors.push(name);
      return req.respond({ status: 404 });
    }
    return req.respond({ body: readFileSync(file), contentType: types[extname(file)] });
  });

  for (const post of posts) {
    const html = read(decodeURIComponent(post.url) + "index.html");
    const data = html.match(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)
      .map(script => JSON.parse(script.slice(script.indexOf(">") + 1, -9)))
      .find(entry => entry["@type"] === "BlogPosting");
    assert(data?.author.name && data.url === origin + post.url, post.url);
  }
  for (const file of ["sitemap.xml", "feed.xml"]) {
    const links = await page.evaluate(xml => {
      const doc = new DOMParser().parseFromString(xml, "application/xml");
      if (doc.querySelector("parsererror")) throw Error("Invalid XML");
      return [...doc.querySelectorAll("loc, item > link")].map(el => el.textContent);
    }, read(file));
    assert(links.length && links.every(link => link.startsWith(origin + "/")), file);
    if (file === "sitemap.xml") {
      for (const post of posts) assert(links.includes(origin + post.url), post.url);
    }
  }
  await page.goto(origin + "/tags/");
  const topics = await page.$$eval(".tag-title", nodes => nodes.map(node => [
    node.querySelector("span").textContent.slice(1),
    [...node.nextElementSibling.querySelectorAll("a")].map(a => a.pathname)
  ]));
  const anchors = await page.$$eval(".tag-title", nodes => nodes.map(node => node.id));
  assert(anchors.every(Boolean) && new Set(anchors).size === anchors.length, "Empty or duplicate topic anchor");
  const tags = new Set(posts.flatMap(post => post.tags));
  assert.equal(topics.length, tags.size);
  for (const [tag, urls] of topics) {
    assert.deepEqual(urls, posts.filter(post => post.tags.includes(tag)).map(post => post.url), tag);
  }
  const byTag = new Map(topics);
  const groups = files.filter(f => /^category\/[^/]+\/index.html$/.test(f));
  assert.equal(groups.length, new Set(posts.map(post => post.categories).filter(Boolean)).size);
  for (const file of groups) {
    await page.goto(origin + "/" + file.replace("index.html", ""));
    const category = await page.$eval(".title-category", el => el.textContent);
    const cards = await page.$$eval(".box-item", cards => cards.map(card => ({
      url: card.querySelector(".post-link").pathname,
      tags: [...card.querySelectorAll(".tags a")].map(link => link.textContent.slice(1))
    })));
    const expected = posts.filter(post => post.categories === category).map(post => ({
      url: post.url,
      tags: post.tags.filter(tag => tag !== category && byTag.get(tag).length > 1)
    }));
    assert.deepEqual(cards, expected, file);
  }
  console.log(`Verified ${groups.length} categories and card tags`);
  console.log(`Verified RSS, sitemap and ${tags.size} topics across ${posts.length} posts`);

  for (const width of [390, 1440]) {
    await page.setViewport({ width, height: 850 });
    await page.goto(origin + "/");
    const covers = await page.$$eval(".cover img", images => images.map(img => [img.loading, img.fetchPriority]));
    assert.deepEqual(covers[0], ["eager", "high"]);
    assert(covers.slice(1).every(([loading, priority]) => loading === "lazy" && priority !== "high"));
    const titles = await page.$$eval(".box-item .post-title", nodes => nodes.map(node => node.innerText.trim()));
    assert.deepEqual(titles, posts.slice(0, titles.length).map(post => post.title));
    assert(titles.length);
    await page.click("#menu");
    await page.waitForSelector('#sidebar.open a[href="/tags/"]');
    await page.keyboard.press("Escape");
    await page.waitForSelector("#sidebar[inert]");
    requests = 0;
    for (let i = 0; i < 3; i++) {
      await page.click("#search");
      await page.waitForSelector(".search-field:focus");
      if (!i) {
        await page.keyboard.type("vLLM");
        await page.waitForSelector('.search-results a[href="/sparse-computation-memory-management-on-llm-inference/"]');
      }
      await page.keyboard.press("Escape");
      await page.waitForSelector(".search-overlay", { hidden: true });
    }
    assert.equal(requests, 1);
    await Promise.all([page.waitForNavigation(), page.click(".pagination .next")]);
    assert.equal(page.url(), origin + "/page/2/");
    await page.goto(origin + "/sparse-computation-memory-management-on-llm-inference/");
    assert(await page.$("pre .copy-button"));
    if (width < 1024) await page.click(".toc-mobile summary");
    const links = await page.$$(width < 1024 ? ".toc-mobile-nav a" : ".toc-sidebar-nav a");
    const id = await links[2].evaluate(a => decodeURIComponent(a.hash.slice(1)));
    await links[2].click();
    await page.waitForFunction(id => {
      const top = document.getElementById(id).getBoundingClientRect().top;
      const header = document.querySelector("header").getBoundingClientRect().bottom;
      return decodeURIComponent(location.hash) === "#" + id && top >= header && top < header + 32;
    }, {}, id);
    assert.deepEqual(errors, []);
    console.log(`${width}px search, pagination and table of contents OK`);
  }
} finally {
  await browser.close();
}
