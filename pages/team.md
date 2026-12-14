---
title: Team
layout: research_page
nav_section: team
description: "Contributions across DSP, machine learning, datasets, and research software."
---
<span id="team" class="legacy-anchor" aria-hidden="true"></span>
<span id="project-members" class="legacy-anchor" aria-hidden="true"></span>
<div class="team-members">
{% for member in site.data.team %}
  <section class="team-member">
    <h2>{{ member.name }}</h2>
    <p class="team-summary">{{ member.areas }}</p>
    <ul>{% for contribution in member.contributions %}<li>{{ contribution.text }}</li>{% endfor %}</ul>
  </section>
{% endfor %}
</div>
<p class="small contribution-note">Contributions combine repository records and contributor-confirmed work. Collaborative research extends beyond Git history; summaries remain available for team review.</p>

<span id="course-deliverables" class="legacy-anchor" aria-hidden="true"></span>
<span id="references-and-context" class="legacy-anchor" aria-hidden="true"></span>
## Project resources

<div class="project-resources">
  <section><h3>{% include icon.html name="file-text" %} Course documents</h3><ul><li><a href="{{ '/pages/results/index.html' | relative_url }}">Final report and results (this website)</a></li><li><a href="{{ '/docs/EECS351_Finalized.pdf' | relative_url }}">Earlier project document (PDF)</a></li><li><a href="{{ '/docs/EECS351_ProjectRequirements.pdf' | relative_url }}">Course project requirements</a></li></ul></section>
  <section><h3>{% include icon.html name="book-open" %} Research records</h3><ul><li><a href="{{ '/pages/references.html' | relative_url }}">References</a> · <a href="{{ '/pages/progress.html' | relative_url }}">Project history</a></li><li><a href="{{ '/docs/task1.html' | relative_url }}">CIFAKE</a> · <a href="{{ '/docs/task2.html' | relative_url }}">Spectral features</a> · <a href="{{ '/docs/task3.html' | relative_url }}">Classifiers</a> · <a href="{{ '/docs/task4.html' | relative_url }}">Noise residuals</a></li><li><a href="https://github.com/eecs351-team/EECS351-project">GitHub repository</a></li></ul></section>
</div>
