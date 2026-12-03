---
title: Team
layout: research_page
nav_section: team
description: "A student research project for EECS 351: Digital Signal Processing, University of Michigan, Fall 2026."
---
<span id="team" class="legacy-anchor" aria-hidden="true"></span>
## Project members

These contribution summaries are a **draft for team review**, based on project
documentation and repository history through December 2, 2026 (`e73d562`).
Research discussions and collaborative work are not fully represented by Git
activity. Documented assignments are retained where individual attribution is
unresolved.

<div class="team-members">
{% for member in site.data.team %}
  <section class="team-member">
    <h3>{{ member.name }}</h3>
    <p class="small">{{ member.areas }}</p>
    <ul>{% for contribution in member.contributions %}<li>{{ contribution.text }}</li>{% endfor %}</ul>
    <a href="{{ member.related_url | relative_url }}">{{ member.related_label }}</a>
  </section>
{% endfor %}
</div>

## Course deliverables

The official project title is **AI-Generated Image Detection Using DSP and Machine
Learning**. Historical reports and technical records remain available at their
existing locations.

{% for file in site.static_files %}{% if file.extname == '.pdf' %}
- [{{ file.basename | replace: '_', ' ' }}]({{ file.path | relative_url }})
{% endif %}{% endfor %}

[CIFAKE technical record](../docs/task1.md) · [Feature comparison report](../docs/task2.md) ·
[Classifier comparison report](../docs/task3.md) · [Research timeline](progress.md)

## References and context

[The numbered bibliography](references.md) preserves the original citation
relationships, papers, and dataset sources. The [research background](background.md)
explains why frequency-domain methods are being investigated.

This site represents a student course project and does not claim official
University of Michigan endorsement or formal approval of course-requirement coverage.
