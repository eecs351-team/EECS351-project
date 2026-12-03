---
title: Search technical documentation
documentation_search: true
---

<span id="search-technical-documentation" class="legacy-anchor" aria-hidden="true"></span>

Search methods, experiment guides, mathematical definitions, architecture, and
historical reports. The documentation index below works without JavaScript.

<form class="search-form" role="search" data-search data-index="{{ '/assets/search-index.json' | relative_url }}" hidden>
  <label for="documentation-query">Search the research website</label>
  <input id="documentation-query" type="search" name="q" autocomplete="off" placeholder="Try noise, PCA, or wavelet" aria-describedby="search-status">
</form>
<p id="search-status" class="small" role="status" aria-live="polite">Browse all documentation below.</p>
<div id="search-results"></div>
<noscript><p>Search requires JavaScript. All documents are linked in the index below.</p></noscript>

## Documentation index

{% assign documents = site.pages | sort: 'title' %}
{% for section in site.data.navigation %}
<section class="documentation-section">
  <h3>{{ section.title }}</h3>
  <ul>{% for document in documents %}{% if document.nav_section == section.section and document.title and document.documentation_search != true and document.search_exclude != true %}
    <li><a href="{{ document.url | relative_url }}">{{ document.title }}</a></li>
  {% endif %}{% endfor %}</ul>
</section>
{% endfor %}
