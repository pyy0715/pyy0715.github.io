# Jekflix Template

![Jekflix Template Cover Image](https://res.cloudinary.com/dm7h7e8xj/image/upload/v1505354182/jekflix-logo_mfngps.png)

See it live on [PYY0715's Tech Blog](https://pyy0715.github.io/).

## What is it?

[Jekflix](https://github.com/thiagorossener/jekflix-template) is a Jekyll theme inspired by Netflix. This repo uses it for a blog about machine learning, MLOps and Kubernetes.

## Features

- Live search by title, category or tag
- [Tags page](https://pyy0715.github.io/tags/)
- Estimated reading time and reading progress bar
- Table of contents and copy buttons for code blocks
- Math expressions with MathJax
- [RSS feed](https://pyy0715.github.io/feed.xml)

## Setup

With Ruby 3.2 and Node.js 22 installed, run the following from the project directory.

```sh
bundle install
npm ci
npm run dev
```

Open [http://127.0.0.1:4000/](http://127.0.0.1:4000/) to preview the blog.

Run `npm test` to build the site and run the browser checks.

## Posts

Add a Markdown file to [`_posts`](_posts/) using the filename `YYYY-MM-DD-title.md`. Set `category` and `tags` in the front matter.

Every tag appears in search and on the tags page. Post cards show a tag once two posts share it, unless it repeats the category.

## Author

[Thiago Rossener](https://rossener.com/)

## License

*Jekflix Template* is available under the [MIT license](LICENSE).
