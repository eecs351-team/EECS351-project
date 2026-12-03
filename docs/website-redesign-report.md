---
title: Website redesign report
---

<span id="website-redesign-report" class="legacy-anchor" aria-hidden="true"></span>

## A. Design summary

The site now presents the project as a research narrative: question, experimental
scope, interpretable methods, measured evidence, limitations, and reproduction.
Michigan Blue `#00274C` anchors the header, hero, and footer; Maize `#FFCB05`
identifies actions and the strongest observed chart rows. White and pale gray
sections, system fonts, restrained borders, and readable line lengths support
scientific material. The site uses no official University mark and explicitly
identifies itself as a student course project.

The overview combines existing real/generated face examples, data-derived
headline metrics, a contextualized research progression, an original workflow
diagram, selected findings, dataset roles, and the course-requirement mapping.
Numerical claims link to Results and describe the current test set rather than
claiming universal detection performance.

## B. Before and after information architecture

Before: Home, Background, Datasets, Methods, Classification, Results, Progress,
Team, Reproducibility, References, with nested transform/result/technical pages.

After: **Overview, Datasets, Methods, Results, Reproducibility, Team**, plus GitHub.
The horizontal navigation becomes a keyboard-operable disclosure on small screens.
Background, Classification, Progress, and References retain their URLs as
secondary resources. Technical search remains available from the footer.

| Content | Current owner |
| --- | --- |
| Research question and selected findings | Overview |
| Dataset provenance, splits, limitations | Datasets |
| Transforms, features, preprocessing, model selection | Methods |
| Full numerical comparisons and interpretation | Results |
| Commands, environment, architecture and detailed reports | Reproducibility |
| Documented contributions and course PDFs | Team |

Duplicate classifier/feature score tables were consolidated on Results.
Classification now explains model definitions and evaluation context. Progress
retains the research history and planned work, with links to canonical evidence.
Original technical reports retain their detailed historical numerical records.

## C. Website file structure

```text
index.md                         Overview
pages/
  datasets.md                    Dataset provenance and splits
  methods/index.md               Methods summary
  methods/*.md                   Retained mathematical explanations
  results/index.md               Canonical evidence and interactive chart
  results/*.md                   Retained detailed analyses
  reproducibility.md             Commands and technical resources
  team.md                        Contributions and deliverables
  background.md                  Retained secondary context
  classification.md              Retained model/evaluation context
  progress.md                    Retained history and next steps
  references.md                  Retained numbered bibliography
_layouts/research*.html           Shared shell, overview and article layouts
_includes/research_*.html         Header, footer, pipeline and visualizations
_includes/figure.html             Original images, dimensions and captions
_sass/research/                   Tokens, layout, components and charts
_sass/color_schemes/michigan.scss  Retained technical theme palette
assets/css/research.scss          Research stylesheet entry point
assets/js/navigation.js           Mobile navigation
assets/js/results.js              Feature/metric chart selection
assets/images/favicon.svg        Original typographic student-project icon
_data/navigation.yml             Six-item navigation
_data/research.json               Derived display data
scripts/sync_site_data.py         CSV/JSON validation and data generation
scripts/check_website.py          Rendered link, asset and fragment checks
docs/website-maintenance.md       Team maintenance guide
docs/website-redesign-report.md   This report
search.md                        Technical search landing page
Gemfile                          Local GitHub Pages-compatible preview
```

Scientific Python modules and website scripts remain separate. Browser code is
plain JavaScript. The site has no Node build, new Jekyll plugin, chart service,
external font, or application framework dependency.

## D. Visualization summary

| Visualization | Source and behavior |
| --- | --- |
| Seven-stage workflow | Original HTML/CSS diagram; explicitly qualifies conditional PCA and exploratory-analysis scope |
| Research progression | Four static bars; stored feature/classifier accuracy, plus balanced chance baseline; distinguishes training procedures |
| Dataset split bars | Processed train/test counts from published metadata; explicit class labels |
| Feature composition | 11 bands + 127 radial + 1,024 log-DCT + 32 grid dimensions; distinguishes unwindowed combined radial features |
| Feature comparison | All 12 published feature groups; exact static table and CSV links |
| Classifier comparison | All 18 configurations; three feature groups × five selectable metrics; six bars per view |
| Best confusion matrix | Stored TN/FP/FN/TP with actual/predicted axes and class labels |
| Window comparison | Unmodified original mean spectra with/without Hann tapering |

Existing face examples, transforms, radial spectra, grid analysis, and CIFAKE
figures remain full-resolution linked images. Captions explain their experimental
scope. Image dimensions are derived from PNG headers to reserve layout space.

All numeric charts derive from `docs/results/faces_metrics.csv`,
`task3_metrics.csv`, `faces_metadata.json`, and `task3_metadata.json`. Their hashes
are recorded in `_data/research.json`. Liquid renders the static charts/tables;
the interactive chart consumes the same embedded JSON. Its selectors stay
disabled if interactive data is malformed. With JavaScript disabled, all 12
feature rows and 18 classifier rows remain readable in expandable tables, and
the mobile navigation remains visible. Labels, exact values, and bold best-row
text supplement color. Only accuracy and AUC have a 0.50 reference line.

No per-image scores were available for ROC reconstruction; no ROC curves,
confidence intervals, or significance tests have been invented.

## E. Content preservation report

All original page URLs remain available, including Background, Classification,
Progress, References, transform explanations, dataset-specific analyses, and
`docs/task1.html`, `docs/rajuface.html`, `docs/task2.html`, `docs/task3.html`.
Compatibility anchors retain renamed original headings on redesigned pages.
Numbered references, course PDFs, exact documented team contributions, original
figures, and original CSV/JSON downloads remain accessible.

Background, Classification, Progress, and References leave the primary navigation
without being deleted. Task 2 and Task 3 are grouped under Reproducibility;
only their frontmatter parent changes. Detailed transform explanations retain
Just the Docs, MathJax, code highlighting, and search.

Scientific caveats are explicit: the current test set informed research choices;
it is not a final untouched holdout. Feature-comparison scaling precedes the
internal LogisticRegressionCV folds, while classifier comparison fits scaler
and conditional PCA inside its training folds. The progression is not presented
as a controlled ablation. Planned robustness/residual experiments remain planned.

## F. Validation report

Validation uses the actual generated site under `/EECS351-project/`, not a
domain-root substitute. A GitHub Pages 232 / Jekyll 3.10.0 build uses the existing
Just the Docs v0.12.0 remote theme and repository configuration.

The local browser matrix covers 1440, 1024, 768, and 390 pixels, including
Overview, Datasets, Methods, Results, technical reports, and mathematical pages.
Checks include horizontal overflow, original image loading, active navigation,
all 15 classifier feature/metric combinations against embedded source data,
mobile menu opening/Escape/focus, keyboard Tab movement, no-JavaScript static
tables/navigation, search, MathJax, and browser runtime/resource errors.

The rendered-site checker traverses all HTML internal links, images, assets,
fragments, retained technical URLs, duplicate IDs, and image alt attributes. It
also checks that scientific source, datasets, outputs, scripts, and temporary
runtime directories are absent from the published site. The data generator's
`--check` verifies that derived presentation data matches all four source files.
Scientific artifacts are checked against the pre-redesign SHA-256 inventory.

Local screenshots and machine-readable browser results are saved in the ignored
`tmp/website-redesign-preview/` directory. Representative files are
`overview-1440.png`, `overview-390.png`, `results-1440.png`, `results-390.png`,
and `validation.json`; these are review artifacts and are not deployed assets.

Final local validation, 2026-12-01:

| Check | Result |
| --- | --- |
| GitHub Pages-compatible Jekyll build | Passed; 30 HTML pages |
| Internal links and assets | 1,141 valid; no missing targets |
| Fragment links | 216 valid; no missing anchors |
| Original page heading compatibility | All 65 checked original headings retained |
| Viewports | 1440, 1024, 768, 390 px; no page-level horizontal overflow |
| Image loading | No broken images on the browser-tested pages |
| Classifier interaction | All 15 feature/metric combinations match source values |
| Mobile keyboard navigation | Menu open, Escape close, focus restoration and Tab verified |
| JavaScript disabled | Six static classifier bars, 12/18-row tables and navigation available |
| Technical search | Wavelet query returned 15 matches |
| Mathematical rendering | Logistic equation and 11 FFT expressions rendered |
| Browser errors | Zero runtime, console-error or resource-failure events |
| Source-derived data | All four original source files match generated display data |
| Protected scientific artifacts | All 79 SHA-256 hashes unchanged |
| Technical report bodies | Task 2 and Task 3 unchanged beyond frontmatter parent |
| JavaScript syntax and whitespace checks | Passed |

The retained technical classifier table scrolls within its container on mobile;
it does not widen the document. Figures below the fold load lazily in normal use;
the screenshot pass waits for their decoding before capturing the entire page.
Preview browsers, HTTP servers, and temporary drive aliases were closed after
validation. No remote deployment, hosted-domain rendering, Safari/Firefox,
screen-reader session, or comprehensive automated accessibility audit is claimed.
MathJax retains its existing external CDN dependency. The live site and University
brand pages were not consistently accessible from this environment; the official
published palette is linked in the maintenance guide.

## G. Maintenance guide

See [Website maintenance](website-maintenance.md) for the complete instructions.
Edit Markdown to update content; modify `_data/navigation.yml` for navigation;
edit one shared include to update repeated components; change `_tokens.scss` for
palette and sizing. Reuse the chart/figure includes when adding presentation.

For new measured results, preserve historical files, deliberately select the new
source version in the generator, review narrative scope, regenerate
`_data/research.json`, and run its `--check`. Add new figure files rather than
overwriting historical evidence. Preserve relative URLs and existing headings.

```bash
python scripts/sync_site_data.py --check
bundle install
bundle exec jekyll build
python scripts/check_website.py --site _site
bundle exec jekyll serve
```

Open `http://localhost:4000/EECS351-project/`. Team-approved commits and pushes
continue through the existing GitHub Pages publication mechanism. This work
does not commit, push, publish, or modify repository hosting settings.

## H. Scope preservation

Python scientific source, tests, requirements, original experiment PNGs,
original CSV/JSON records, and original course PDFs are unchanged. No experiment
was rerun and no scientific method or hyperparameter was altered.

Exceptions are presentation/documentation changes: primary-page content was
reorganized; scientific limitations were clarified; `docs/task2.md` and
`docs/task3.md` change only their frontmatter parent; the software reproducibility
guide and README now describe the existing local-preview Gemfile and website
workflow. Historical technical-report bodies and course PDF contents remain
unchanged. The original MathJax configuration remains intact; its shared head
include gains only the project favicon link.
