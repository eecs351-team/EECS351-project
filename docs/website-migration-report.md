---
title: Unified website migration report
---

Consolidation date: December 3, 2026. Starting cutoff and fetched remote main:
`e73d5620d23e8b6a6e8dc0dd2f3c63ff6b95a528`. The starting working tree was clean.
This report supplements the historical [redesign report](website-redesign-report.md);
its dated validation results and design history remain intact.

The contribution review below records the earlier audit. Current
[Team descriptions](../pages/team.md) incorporate subsequent contributor-confirmed
information; the current evidence conventions are in the maintenance guide.

## Latest research extension

The fifth semantic workflow, `src.experiments.noise_residual`, describes fine
residual variation with 53 features (groups of 6, 8, 6, 12, 16, and 5), then
evaluates noise-only and spectral–noise fusion alongside spectral-only controls.
It uses matching seeded face samples, RGB-dependent statistics and exact
grayscale preprocessing. The same balanced 10,000/2,000-image train/test scope,
seed 42, native 256 × 256 resolution, and REAL=0/FAKE=1 labels are verified.

The best observed model remains **{{ site.data.research.best.classifier }}** with
**{{ site.data.research.best.accuracy_display }}** accuracy, ROC AUC
**{{ site.data.research.best.auc_display }}**, and F1
**{{ site.data.research.best.f1_display }}**. Spectral-only remains
**{{ site.data.research.best_spectral.accuracy_display }}**. These values are
rendered from the existing generated dataset. Complete uncertainty, paired
outcomes, and confusion counts belong on [Results](../pages/results/index.md).

## Unified architecture

```text
_config.yml
index.md
search.md
_layouts/
  research.html
  research_home.html
  research_page.html
  technical_page.html
_includes/
  figure.html
  head_custom.html
  research_breadcrumb.html
  research_classifier_chart.html
  research_compare.html
  research_composition.html
  research_feature_chart.html
  research_footer.html
  research_header.html
  research_noise_chart.html
  research_noise_table.html
  research_paired_tests.html
  research_pipeline.html
  research_progression.html
  research_residual_method.html
  research_toc.html
_sass/research/
  _charts.scss
  _components.scss
  _layout.scss
  _technical.scss
  _tokens.scss
_data/
  navigation.yml
  research.json
  team.yml
assets/
  css/research.scss
  images/favicon.svg
  js/navigation.js
  js/results.js
  js/search.js
  search-index.json
scripts/
  sync_site_data.py
  check_website.py
pages/                         Scientific articles and method/result detail pages
docs/                          Workflow guides, historical reports, figures, records
```

Global defaults make new Markdown technical documentation. Presentation pages
and method/result directories use scoped defaults; the six landing pages retain
their existing presentation layouts. Every layout inherits `research.html`.
Technical reading arrangements differ inside the shared shell, with static H2
tables of contents, breadcrumbs, scrollable code/tables/math, and return links.

Removed: the remote theme declaration; remote-theme/include-cache plugin
configuration; legacy color-scheme/custom-theme SCSS; theme-only search,
callout/sidebar/edit-link/footer settings and page frontmatter. SEO and relative
Markdown links remain active. The Gemfile, GitHub Pages model, baseurl, and url
are preserved. No frontend framework or backend was introduced.

## Legacy page migration table

All rows inherited Just the Docs through `default` before this migration.
Every existing URL is retained; all original rendered heading fragments are
compared against a baseline build. The six already-custom landing pages also
continue using the research shell.

| Source | Previous layout | New layout | Parent navigation | Existing URL | Validation |
| --- | --- | --- | --- | --- | --- |
| `search.md` | default | `technical_page` | Reproducibility | `/search.html` | Preserved; structural/link check |
| `pages/background.md` | default (inherited) | `technical_page` | Overview | `/pages/background.html` | Preserved; structural/link check |
| `pages/classification.md` | default (inherited) | `technical_page` | Methods | `/pages/classification.html` | Preserved; structural/link check |
| `pages/methods/dct.md` | default (inherited) | `technical_page` | Methods | `/pages/methods/dct.html` | Preserved; structural/link check |
| `pages/methods/dwt.md` | default (inherited) | `technical_page` | Methods | `/pages/methods/dwt.html` | Preserved; structural/link check |
| `pages/methods/fft.md` | default (inherited) | `technical_page` | Methods | `/pages/methods/fft.html` | Preserved; structural/link check |
| `pages/methods/filtering-sampling.md` | default (inherited) | `technical_page` | Methods | `/pages/methods/filtering-sampling.html` | Preserved; structural/link check |
| `pages/progress.md` | default (inherited) | `technical_page` | Overview | `/pages/progress.html` | Preserved; structural/link check |
| `pages/references.md` | default (inherited) | `technical_page` | Team | `/pages/references.html` | Preserved; structural/link check |
| `pages/results/cifake.md` | default (inherited) | `technical_page` | Results | `/pages/results/cifake.html` | Preserved; structural/link check |
| `pages/results/rajuface.md` | default (inherited) | `technical_page` | Results | `/pages/results/rajuface.html` | Preserved; structural/link check |
| `docs/architecture.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/architecture.html` | Preserved; structural/link check |
| `docs/experiments/cifake_analysis.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/experiments/cifake_analysis.html` | Preserved; structural/link check |
| `docs/experiments/classifier_comparison.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/experiments/classifier_comparison.html` | Preserved; structural/link check |
| `docs/experiments/feature_comparison.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/experiments/feature_comparison.html` | Preserved; structural/link check |
| `docs/experiments/noise_residual.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/experiments/noise_residual.html` | Preserved; structural/link check |
| `docs/experiments/rajuface_analysis.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/experiments/rajuface_analysis.html` | Preserved; structural/link check |
| `docs/rajuface.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/rajuface.html` | Preserved; structural/link check |
| `docs/refactoring-report.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/refactoring-report.html` | Preserved; structural/link check |
| `docs/reproducibility.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/reproducibility.html` | Preserved; structural/link check |
| `docs/task1.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/task1.html` | Preserved; structural/link check |
| `docs/task2.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/task2.html` | Preserved; structural/link check |
| `docs/task3.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/task3.html` | Preserved; structural/link check |
| `docs/task4.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/task4.html` | Preserved; structural/link check |
| `docs/website-maintenance.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/website-maintenance.html` | Preserved; structural/link check |
| `docs/website-redesign-report.md` | default (inherited) | `technical_page` | Reproducibility | `/docs/website-redesign-report.html` | Preserved; structural/link check |

## Scientific presentation

Overview now names spectral and residual statistics, shows data-derived best
accuracy/AUC, and includes both feature pathways. Methods explains Gaussian
reflect boundaries, median residuals, periodic db4 diagonal detail/MAD,
brightness dependence, autocorrelation, color statistics, and fold-fitted
spectral PCA(100) plus 53 standardized residual inputs. The full 1,247 columns
are never described as a single 100-component PCA reduction.

Results preserves the 12-group spectral feature study and six-classifier
interactive chart, then presents residual observations and all five original
noise PNGs. A three-representation/two-classifier grouped comparison supports
accuracy, AUC, F1, precision, and recall, with stored Wilson intervals for
accuracy. Full noise metrics, the best confusion matrix, and exact McNemar
discordant counts/p-values remain accessible. Static bars/tables survive without
JavaScript. The earlier LogisticRegressionCV study is qualified separately from
fold-fitted classifier/fusion comparisons.

All seven existing CSV/JSON sources, source hashes, and original PNG dimensions
remain in the single generated data layer. Regeneration sorts figure paths;
byte hashes reflect this checkout's line endings. No metric or figure changed.
Residuals are described as mixed fine variation, never isolated sensor noise.
The reused test set, limited generator diversity, multiple comparisons,
unestablished compression/resizing/cross-dataset robustness, and need for an
untouched final holdout remain explicit.

Reproducibility now provides setup, dataset preparation, five workflows,
architecture, testing, and raw records. It explicitly identifies feature exports
as the fusion prerequisite; classifier comparison need not run first. Current
test discovery replaces the obsolete current 52-test claim while preserving
historical reports' original counts.

## Contribution review

The internal evidence table was constructed before rewriting Team and is kept
locally under ignored `tmp/unified-before/contributions.md`. It records the
cutoff, representative hashes, mapping evidence, confidence, substantive work,
shared assignments, and unresolved attribution without private addresses.

`epkoch` is supported as Ethan Kocheril by author metadata and project records;
`Justin Zhu`/`Justinquartet` is supported as Jiayuan Zhu. Representative evidence:
early README and figure additions `08eae86`, `fcb3e0f`, `05a1fcb`; spectral and
classifier implementation `80ab312`; initial site `d487f61`; residual/statistics/
tests `e73d562`. Account `har4yyyy`/`CallMeHardy` contributed initial DSP
`6434514`, streaming `90fc8db`, engineering/refactoring `8e23c62`, and Michigan
redesign `fedaf66`; its mapping to a listed team member remains unresolved.

Zhirui Wang and Ziyi Xie retain documented dataset selection/processing and
experimental collaboration from `80ab312`. Their individual workflow ownership
is not guessed. `_data/team.yml` stores concise draft descriptions, separating
repository evidence from documented assignments. No rankings, counts, effort
percentages, or inferred credential-based authorship appear on Team. Offline
literature reading, discussions, decisions, and collaborative work remain
outside Git's complete coverage. This migration's changes are excluded from the
retrospective attribution.

## Validation report

| Check | Outcome and practical scope |
| --- | --- |
| Dependencies | Installed unchanged GitHub Pages bundle 232 satisfies `bundle check`; installation was unnecessary. |
| Jekyll build | PASS with Jekyll 3.10.0, using the actual repository through an ASCII path alias; no remote theme requested or downloaded. |
| Data synchronization | PASS for all seven sources; repeated regeneration is deterministic. All numerical generated data is unchanged. Sorted figure metadata and checkout-specific byte hashes are the only research JSON changes. |
| Metrics and feature definitions | Noise metadata feature names and dimensions match `NOISE_COLUMNS`; all 12 accuracy/precision/recall/F1/confusion/Wilson records agree. Paired discordant counts reproduce stored exact p-values. |
| Rendered website checker | PASS: all 33 HTML pages use the single shell, all 26 formerly legacy pages migrated, one H1 per page, no duplicate IDs, valid local links/assets/fragments, and no private source/runtime directories published. |
| URL/anchor compatibility | All 32 original public URLs and all 160 original heading fragments preserved against a fresh baseline build. Prior in-page TOC fragments are also retained. |
| Scientific tests | PASS: all 63 existing tests, 82.724 seconds, using the documented process-only `LOKY_MAX_CPU_COUNT=1` Windows workaround. No scientific tests edited. |
| Workflow arguments | All five semantic experiment `--help` commands pass; documented prerequisites and flags checked against implementation. No full training rerun. |
| Desktop/mobile browser | PASS across 29 page/viewport cases at 1440, 1024, 768, and 390 pixels: six primary sections and architecture, run guide, residual report, references, and search. No page-wide overflow or broken images. |
| Interactions | PASS: all 15 spectral-classifier feature/metric selections and five fusion metric selections; mobile open/Escape/focus behavior and keyboard navigation. |
| Search | PASS: 32 indexed documents, working multiword/title search, member descriptions indexed without raw Liquid template text; complete static index when JavaScript is disabled. |
| Downloads | PASS: 13 result/PDF HTTP downloads match their original files byte-for-byte. |
| Static evidence | PASS with JavaScript disabled: spectral and fusion bars, complete 12/18/12-row tables, and visible navigation. |
| Equations | MathJax loads from the existing CDN and renders report equations; three Methods inline formulas were corrected to Kramdown math delimiters. Displayed equations stay within mobile containers. |
| Browser errors | No site console exceptions or failed requests in the completed browser run. |
| Research preservation | 91-file before/after inventories and SHA-256 hashes match, including untracked protected-file checks; no changes to `src/`, `tests/`, requirements, original results/figures, root scientific PNGs, or PDFs. |
| Preview server | Jekyll serves HTTP 200 under `/EECS351-project/` on an available loopback port. This host refuses port 4000 even outside the sandbox; the alternate-port preview preserves the real project subpath. |

Screenshots and machine-readable browser/check/preservation records are retained
locally under ignored `tmp/unified-preview/` and `tmp/unified-before/`. They cover
Overview, Results, Reproducibility, a technical document, and Team with the same
header/footer. Browser automation checks representative pages and interactions;
manual screen-reader testing and other browser engines were not performed.
MathJax still needs the existing external CDN; static documentation/navigation,
figures, result tables, and the search index remain local.

## Deployment inspection

Git fetch confirmed local and remote main at the cutoff. Public GitHub deployment
records and the [existing Pages run](https://github.com/eecs351-team/EECS351-project/actions/runs/46954260753) report success for
`e73d562` on `main`, December 2, 2026. The Pages configuration endpoint was
unavailable to anonymous requests (404), so branch-root settings were not
authenticated. Direct live HTTP checks returned 200 with a December 2
Last-Modified value: Overview displayed the latest best accuracy while
Architecture still referenced Just the Docs. This confirms a layout-architecture
issue in the deployed cutoff, rather than a failed latest deployment. There is no tracked custom workflow. No repository setting,
workflow, commit, push, or deployment was created by this task.

## Maintenance handoff

The [maintenance guide](website-maintenance.md) documents page creation and
layout inheritance, static technical navigation, semantic experiment extension,
scientific synchronization, figures/charts, team evidence review, local search,
preview/validation, and GitHub Pages publishing. Use these shared components and
defaults when adding content so new pages retain the same visual identity.
