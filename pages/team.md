---
title: Team
layout: research_page
nav_order: 6
nav_section: team
description: "A student research project for EECS 351: Digital Signal Processing, University of Michigan, Fall 2026."
---
<span id="team" class="legacy-anchor" aria-hidden="true"></span>
## Project members

The contributions below retain the team's existing documented assignments.

| Team member | Documented contribution |
| --- | --- |
| Ethan Kocheril | Experiments; paper research |
| Jiayuan Zhu | Experiments; website development |
| Zhirui Wang | Experiments; dataset selection and processing |
| Ziyi Xie | Experiments; dataset selection and processing |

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
