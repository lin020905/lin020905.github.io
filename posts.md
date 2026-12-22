---
title: /posts
nav_zh: /文章
nav_en: /posts
layout: page
permalink: /posts/
valley_card: posts.md
---

<section data-lang="zh">
<h1>文章</h1>
</section>
<section data-lang="en">
<h1>Posts</h1>
</section>

<ul class="post-list">
{%- for post in site.posts limit: 5 -%}
  <li>
    [ {{ post.date | date: "%Y-%m-%d" }} ] <a href="{{ post.url | relative_url }}">{%- if post.title_zh and post.title_en -%}<span class="lang-inline" data-lang="zh">{{ post.title_zh | escape }}</span><span class="lang-inline" data-lang="en">{{ post.title_en | escape }}</span>{%- else -%}{{ post.title | escape }}{%- endif -%}</a>
  </li>
{%- endfor -%}
</ul>
{%- if site.posts.size > 5 -%}
<div class="hero-card-actions">
  <a class="hero-cta" href="{{ '/posts/all/' | relative_url }}">
    <span class="lang-inline" data-lang="zh">更多文章</span>
    <span class="lang-inline" data-lang="en">more</span>
    <span class="hero-cta-arrow" aria-hidden="true">→</span>
  </a>
</div>
{%- endif -%}
