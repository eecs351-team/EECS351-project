---
title: Website maintenance
parent: Reproducibility
nav_exclude: true
---

# Website maintenance

The public research pages use a small Jekyll presentation layer. Detailed
references retain Just the Docs v0.12.0, including search, syntax highlighting,
MathJax, and their existing URLs. Python experiments are independent of this layer.

## Files and ownership

```text
index.md                         Overview content
pages/                           Datasets, Methods, Results, Reproducibility, Team
_layouts/research*.html           Shared shell, home, and article layouts
_includes/research_*.html         Navigation, footer, pipeline, charts, comparisons
_includes/figure.html             Accessible original-figure links and captions
_sass/research/                   Tokens, layout, components, charts
_sass/color_schemes/michigan.scss  Theme colors for retained technical documents
_sass/custom/custom.scss          Technical document adjustments
assets/css/research.scss          Research stylesheet entry point
assets/js/navigation.js           Accessible mobile disclosure navigation
assets/js/results.js              Classifier feature/metric selection
_data/navigation.yml             The six research navigation items
_data/research.json               Generated presentation data; do not edit manually
scripts/sync_site_data.py         Published CSV/JSON → presentation data
scripts/check_website.py          Rendered link, fragment, asset and markup checks
Gemfile                          Optional local GitHub Pages-compatible preview
```

## Edit content and navigation

Use `layout: research_page` for a primary scientific article and
`layout: research_home` for the overview. Set `nav_section` to one of `overview`,
`datasets`, `methods`, `results`, `reproducibility`, or `team` for the active link.
The primary navigation is defined once in `_data/navigation.yml`.

Technical pages use the existing `default` layout. `nav_exclude: true` keeps
secondary material out of the theme sidebar without deleting its URL or removing
it from search. Preserve existing file paths and heading IDs. Compatibility
anchors in the redesigned pages retain old heading fragments.

Content ownership: motivation on Overview; provenance on Datasets; methodology
on Methods; measured findings on Results; operation on Reproducibility; documented
contributions on Team. Background, classification, progress, and references remain
secondary resources. Keep full numerical result tables on Results.

## Update result data

Published source files remain in `docs/results/`: `faces_metrics.csv`,
`task3_metrics.csv`, `faces_metadata.json`, `task3_metadata.json`, and the
noise-residual records `noise_metrics.csv`, `noise_paired_tests.csv`, and
`noise_metadata.json`. Do not modify
historical records to change a chart. For a genuinely new experiment, retain the
old artifacts, add a new version of the records, and deliberately update the
generator's source selection and narrative.

```bash
python scripts/sync_site_data.py
python scripts/sync_site_data.py --check
```

The generator reads every feature/classifier row, validates scores and confusion
counts, derives the best row and headline progression, records source SHA-256
hashes, and extracts PNG dimensions. It requires only Python's standard library.
It intentionally requires review when the published 12-group/18-configuration/
12-noise-row/4-pair scope changes. It also checks that the noise experiment used
the same image counts and that its spectral rows reproduce the classifier rows. Commit regenerated `_data/research.json` with the content update.
GitHub Pages consumes that committed file; no custom plugin or Node build is used.

Liquid renders headline metrics, static bars, exact tables, split counts, and the
confusion matrix from this one derived dataset. The interactive chart uses the
same data embedded as JSON in the page. There is no independently maintained
JavaScript result array and no browser request to a domain-root data path.
Unavailable data leaves links to the original CSV; malformed interactive JSON
leaves the static chart/table available and the selectors disabled.

## Add a chart or figure

Reuse `research_feature_chart.html`, `research_classifier_chart.html`, or
`research_progression.html` when their scientific comparison applies. A new
metric needs a defined scale and baseline; F1, precision, and recall do not have
a universal 0.50 chance reference. Do not derive ROC curves or uncertainty
intervals from aggregate scores.

Use the shared figure component:

```liquid
{% raw %}{% include figure.html src="/docs/figures/faces/radial_spectrum.png" alt="Describe the measured quantities and classes" caption="Explain the observation and its scope." %}{% endraw %}
```

The include links the original image and lazily loads below-the-fold figures.
The generator supplies their original dimensions to reduce layout shifts. Run it
after adding a PNG. Above-the-fold hero imagery uses eager loading. Keep original
scientific images unchanged; add a new file for new experiment evidence.

## Change shared components or design tokens

Edit `_includes/research_header.html` or `research_footer.html` once for all six
primary pages. Research styles are split into `_layout.scss`, `_components.scss`,
and `_charts.scss`. Shared palette and sizing variables live in `_tokens.scss`.
The technical Michigan color scheme imports the same palette.

Michigan Blue `#00274C` and Maize `#FFCB05` follow the
[University's published palette](https://brand.umich.edu/wp-content/uploads/2025/02/250027-U-M-Style-Guide-February2025.pdf).
Use blue text on maize, readable system fonts, visible keyboard focus, and
labels in addition to chart colors. No official institutional mark is used.

## Local preview and checks

Install Ruby/Bundler and use the included Gemfile. Windows native gems require
RubyInstaller's MSYS2 development tools. Run at the repository root, rather than
at a drive root; the relative-links plugin depends on the working directory.

```bash
python scripts/sync_site_data.py --check
bundle install
bundle exec jekyll build
python scripts/check_website.py --site _site
bundle exec jekyll serve
```

Open `http://localhost:4000/EECS351-project/`. Keep the project base URL while
checking navigation and assets. On this host, portable Ruby and an ASCII path
alias were used to avoid native-tool Unicode encoding problems; those validation
tools are ignored under `tmp/` and are not website runtime dependencies.

Check desktop, tablet, and mobile layouts; both mobile-menu keyboard operations;
all classifier feature/metric selections; the static table with JavaScript off;
technical equations/search; and CSV/PDF downloads. Do not publish `datasets/`,
`outputs/`, caches, virtual environments, `scripts/`, or `tmp/` as site content.

## Existing GitHub Pages publication

The repository continues publishing from the root of `main` with the pinned
remote theme and existing GitHub Pages mechanism. Keep `baseurl: /EECS351-project`
and `url: https://eecs351-team.github.io`. Use `relative_url` for templates and
assets; relative Markdown links are converted by the existing plugin.

After the team reviews and authorizes a commit/push, the existing Pages build
publishes those changes. This redesign does not change publishing branches,
repository settings, or deployment workflows.
