---
title: Website maintenance
---
<span id="website-maintenance" class="legacy-anchor" aria-hidden="true"></span>

All public pages share the local Michigan-inspired Jekyll research shell.
Scientific Python workflows and published evidence are independent of the
presentation layer. The earlier [redesign report](website-redesign-report.md)
records its historical dual-layout decision; the
[migration report](website-migration-report.md) supersedes that architecture.

## Files and ownership

```text
_layouts/
  research.html                 Only HTML document shell
  research_home.html            Homepage → research
  research_page.html            Scientific articles → research
  technical_page.html           Long-form documentation → research
_includes/
  research_header.html          Global navigation and mobile menu
  research_footer.html          Shared resources and course context
  research_breadcrumb.html      Parent section and current document
  research_toc.html             Static links to rendered H2 sections
  research_pipeline.html        Spectral and residual pathways
  research_method_overview.html Methods-only input → DSP → classification → evaluation
  research_feature_branches.html Methods-only parallel feature refinements
  research_stacking.html        Methods-only three-SVM OOF architecture
  research_composition.html     Published spectral dimensions
  research_improvement_composition.html  Improved spectral/residual dimensions
  research_*chart.html          Data-driven charts and complete tables
  research_improvement_pairs.html  Improved paired comparisons
  research_paired_tests.html    Stored paired outcomes and qualifications
  figure.html                   Original-image link, alt text, caption, dimensions
  head_custom.html              Favicon and MathJax
  icon.html                     Decorative local Lucide SVG symbols
_sass/research/
  _tokens.scss                  Authoritative design tokens
  _layout.scss                  Shell, typography, responsive navigation
  _components.scss              Scientific figures, tables, content components
  _charts.scss                  Shared scales and chart layouts
  _methodology.scss             Responsive Methods diagrams and Results stage numbers
  _technical.scss               Reading column, breadcrumbs, TOC, search
assets/css/research.scss         One stylesheet entry point
assets/js/navigation.js          Mobile disclosure, Escape, and focus behavior
assets/js/results.js             Spectral and grouped fusion metric controls
assets/js/search.js              Local documentation search
assets/search-index.json         Jekyll-generated index; no backend
assets/icons/lucide.svg          Eight pinned Lucide symbols, served locally
assets/icons/LICENSE.txt         ISC and applicable Feather MIT notices
assets/icons/NOTICE.txt          Source revision and subset provenance
_data/navigation.yml            Six primary sections
_data/research.json              Generated canonical data; never hand-edit
_data/fusion_improvement.json    Generated disjoint-holdout data; never hand-edit
_data/team.yml                   Draft contribution descriptions and evidence
scripts/sync_site_data.py        Canonical source validation and derived data
scripts/sync_fusion_improvement_data.py  Improved-fusion validation and derived data
scripts/check_website.py         Shell, URLs, fragments, assets, search, safety checks
```

## Edit content and navigation

Create a Markdown file with frontmatter:

```yaml
---
title: A semantic experiment or documentation title
nav_section: reproducibility
---
```

The global default is `technical_page`. Files under `pages/` default to
`research_page`; detail pages in `pages/methods/` and `pages/results/` default to
`technical_page` and their parent section. The six landing pages explicitly
select their presentation layout. A new workflow guide in `docs/experiments/`
automatically uses the technical layout and Reproducibility section.

The layout renders the H1 title. Begin the body with prose or H2 headings.
When removing an old body H1, retain its exact ID in a compatibility span.
Keep existing URLs and heading IDs when editing historical material. Archive
filenames may retain task numbers; use semantic names for active headings.

Set `nav_section` to `overview`, `datasets`, `methods`, `results`,
`reproducibility`, or `team`. `_data/navigation.yml` owns the six primary links.
Exact current pages use `aria-current="page"`; secondary pages highlight their
parent with `.is-section`. Breadcrumbs and technical return links derive from
that same navigation data. No legacy sidebar metadata is needed.

Content ownership: research question and headline findings on Overview;
provenance/splits on Datasets; definitions on Methods; complete evidence on
Results; setup/execution/architecture/validation on Reproducibility; team
contributions, references, and course deliverables on Team. Use summaries and
contextual links rather than repeating full numerical tables.

Primary pages tell the essential story. Dataset revisions and loading commands
belong in the run guide; complete feature equations belong in technical reports.
Overview shows the compact shared pipeline and four findings. Methods separates
the two DSP feature branches from the three parallel base classifiers and their
OOF logistic meta-model. Its dedicated includes keep the full architecture off
the homepage. Results leads with the final holdout finding, then distinguishes
historical feature/classifier/reference-fusion comparisons from the four-stage
disjoint-holdout progression and final evaluation. Full tables, diagnostics,
original plots, and PCA/weight sweeps use accessible disclosure sections.
Essential findings, paired discordant counts, and limitations remain visible.
Team keeps member profiles separate from compact
Project resources, retaining the `course-deliverables` anchor.

The footer contains course context, one student-project qualification, and a
small resource navigation. Avoid adding repeated introductions, all member names,
extra chart copies, or decorative cards to fill space. The unused historical
progression display and duplicate residual/fusion diagram were removed. Keep
`research_pipeline.html` concise for Overview; use `research_stacking.html` to
show the different feature dimensions and preprocessing of all three learners.

## Technical documentation styling

Technical documents inherit the same header, footer, stylesheet, and JavaScript
as presentation pages. The technical layout adds breadcrumbs, a static local
table of contents built from rendered H2 IDs, related navigation, and a reading
column. Wide tables/code and displayed equations scroll inside their containers.
On smaller screens the TOC precedes the article. All document links and the TOC
work without JavaScript. Use fenced code and Kramdown math; MathJax renders the
equations in the browser. Existing historical callout classes retain local styles.

## Update result data

The authoritative sources in `docs/results/` are `faces_metrics.csv`,
`faces_metadata.json`, `task3_metrics.csv`, `task3_metadata.json`,
`noise_metrics.csv`, `noise_metadata.json`, and `noise_paired_tests.csv`.
Never edit historical evidence to alter a chart.

```bash
python scripts/sync_site_data.py
python scripts/sync_fusion_improvement_data.py
python scripts/sync_site_data.py --check
python scripts/sync_fusion_improvement_data.py --check
```

The canonical generator checks seeds, balanced counts, labels, score ranges,
confusion counts, spectral-baseline agreement, residual feature groups, fusion
dimensions, stored intervals, and paired accuracy/count consistency. The
improvement generator separately validates the reference/holdout totals, feature
dimensions, display model set, paired gains, and stored confidence intervals.
Both record SHA-256 hashes of actual source bytes. Different checkout line endings
can change byte hashes without changing measurements. Commit reviewed generated
data with the sources that produced it.

Liquid provides headlines, exact tables, static bars, intervals, paired
comparisons, and confusion matrices from `_data/research.json` and
`_data/fusion_improvement.json`. Results embeds chart data separately: the
canonical JSON for the original charts and the improvement JSON for the
reference/holdout comparison. Accuracy/AUC use a 0.50 chance reference; F1,
precision, and recall do not. Wilson intervals are available only where stored,
for accuracy. Never invent ROC curves or uncertainty from an AUC.

For a new experiment, retain existing evidence, publish separately named records,
and deliberately extend the generator's source selection, validation, and
narrative. It intentionally requires review if the current experiment scope
changes. Preserve the distinction between the earlier LogisticRegressionCV
study and the later fold-fitted PCA/classifier comparisons. Update limitations
as evidence warrants; a reused test set is not an untouched final validation set.

## Add a chart or figure

Reuse the shared chart includes when their scientific comparison applies.
Use the original scientific image with meaningful alt text and a scoped caption:

```liquid
{% raw %}{% include figure.html src="/docs/figures/experiment/new.png" alt="Measured quantity, classes, and axes" caption="Observed evidence and its experimental scope." %}{% endraw %}
```

Run the data generator after adding a PNG to record its native dimensions.
The figure include adds a full-resolution link and lazy loading. Preserve
existing scientific images; use new filenames for new evidence. Avoid using
illustrations as measurements or claiming residuals isolate sensor noise.
Use `scroll=true` for wide plots whose labels would shrink excessively on small
screens. The focusable figure container scrolls horizontally while the page stays
within its viewport. Axes, scales, legends, and the original file are preserved.

## Update contributions and audit history

`_data/team.yml` is the only maintained source for member descriptions. The Team
page iterates it; the repository README links to that page. Keep descriptions
concise and comparable in detail, with one short team-review qualification.
`basis` distinguishes repository support, documented assignments, and contributor
confirmation. `evidence` records directly supporting commits;
`corroborating_commits` records matching work when identity mapping is incomplete.
Store confirmation source/date, scope notes, and unresolved questions in the data;
the public template renders only names, summaries, and contribution statements.

Before editing attribution, record a cutoff SHA and the starting local status;
fetch history without merging, then inspect actual diffs and rename-aware
history. Resolve aliases with author metadata, documented names, public account
associations, and co-author trailers. Distinguish authors from committers;
merging, moving files, or uploading generated artifacts does not establish sole
authorship. Do not infer a person from local credentials or an AI-assisted commit.

Construct an internal evidence table with member, contribution, source,
confidence, and notes. Keep private emails out of reports. Retain documented
offline contributions and shared credit. Leave unresolved accounts unassigned
until reliable identity evidence or team review resolves them. Contributor-confirmed
work is an independent valid source of personal credit: an unresolved account
mapping does not invalidate the confirmation. Distinguish that confirmation from
exclusive ownership or proof of a complete alias map. Do not rank members or
calculate effort percentages, and exclude the current task from retrospective
attribution. Record the review date and the cutoff commit's actual date separately.
The updated internal review is retained under ignored `tmp/refinement-before/`;
the earlier audit in `tmp/unified-before/` remains a historical record.

## Search functionality

`search.html` uses the technical layout. `assets/search-index.json` is generated
by Jekyll from all titled public pages, excluding search itself and explicit
`search_exclude: true` pages. Search fetches that local index, matches all query
words, prioritizes title matches, and inserts text through DOM text nodes.
There is no external library or service. Failure leaves the complete static
documentation index available, as does disabling JavaScript. Use a title and
navigation section on each new page so it appears in the correct index group.

## Change shared components or design tokens

Edit the header/footer once for every public page. Michigan Blue `#00274C` and
Maize `#FFCB05` remain the primary palette. Extend the existing research SCSS;
do not add another theme or document shell. Keep readable body text, visible
keyboard focus, white/light-neutral surfaces, restrained highlights, descriptive
chart values, and reduced-motion support. No official institutional mark is used.

Official references: [U-M colors](https://brand.umich.edu/design-resources/colors/)
and [Michigan Engineering Design System 42](https://cm.engin.umich.edu/our-brand/design-system-42/).

### Local icons

Use the eight-icon [Lucide](https://lucide.dev/icons/) subset already stored in
`assets/icons/lucide.svg`. `icon.html` gives every symbol a 24 × 24 viewBox,
2-pixel outline, inherited `currentColor`, and `aria-hidden="true"` /
`focusable="false"`. Pair icons with visible text; icon-only controls need a
meaningful accessible name. Do not add an icon beside every navigation item.

```liquid
{% raw %}{% include icon.html name="terminal" %} Run experiments{% endraw %}
```

The symbols come from the official Lucide repository at the pinned revision in
`NOTICE.txt`; paths are retained unchanged. Download only required SVGs, update
the small sprite, and retain `LICENSE.txt`, including the MIT notice for applicable
Feather-derived icons. No icon font, hotlink, package dependency, or JavaScript
loader is used. These third-party icons are not official university marks.

## Local preview and checks

Use the unchanged GitHub Pages-compatible Gemfile with Ruby/Bundler. Windows
native gems require RubyInstaller's development tools. Run from the repository
root; the relative-links plugin depends on the current working directory.

```bash
python scripts/sync_site_data.py --check
bundle install
bundle exec jekyll build
python scripts/check_website.py --site _site
bundle exec jekyll serve
```

Preview `http://localhost:4000/EECS351-project/`, keeping the project subpath.
For migrations, save a baseline build and pass `--baseline-site PATH` to the
checker to verify original heading fragments as well as URLs. The checker also
requires one research shell, shared header/footer/navigation, one H1, meaningful
image alternatives, valid internal links/assets/fragments, complete search
coverage, and exclusion of private code/data/runtime directories.

Inspect 1440, 1024, 768, and 390 pixel viewports. Check primary and technical
pages, breadcrumbs, menu keyboard/focus behavior, charts and no-script tables,
search and its static fallback, math rendering, downloads, console/network
errors, and page-wide overflow. Verify research preservation with Git diff and
before/after inventories/hashes, including untracked files. Do not rerun full
training just to validate the website. Record environment limitations honestly.

## Existing GitHub Pages publication

Keep `baseurl: /EECS351-project` and `url: https://eecs351-team.github.io`.
Templates/assets use `relative_url`; `jekyll-relative-links` converts Markdown
links and `jekyll-seo-tag` supplies metadata. Both plugins remain in use.
Just the Docs, remote-theme loading, include-cache, and their obsolete settings
and SCSS were removed. The GitHub Pages bundle may still install bundled gems;
no site layout, asset, or build depends on their theme behavior.

Public deployment records show the existing dynamic Pages workflow deploys
`main`. No repository workflow or publishing setting is changed here. After an
authorized commit/push, review GitHub's deployment status and the actual live
site separately from local validation. Do not claim a local build was deployed.
