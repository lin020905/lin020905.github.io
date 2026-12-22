---
title: /posts/all
layout: page
permalink: /posts/all/
valley_card: posts-all.md
---

<section data-lang="zh">
<h1>全部文章</h1>
</section>
<section data-lang="en">
<h1>All posts</h1>
</section>

<ul class="post-list">
{%- for post in site.posts -%}
  <li>
    [ {{ post.date | date: "%Y-%m-%d" }} ] <a href="{{ post.url | relative_url }}">{%- if post.title_zh and post.title_en -%}<span class="lang-inline" data-lang="zh">{{ post.title_zh | escape }}</span><span class="lang-inline" data-lang="en">{{ post.title_en | escape }}</span>{%- else -%}{{ post.title | escape }}{%- endif -%}</a>
  </li>
{%- endfor -%}
</ul>
