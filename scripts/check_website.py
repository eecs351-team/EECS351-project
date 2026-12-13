"""Validate generated research pages and their project-subpath links without network access."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urljoin, urlsplit


class Page(HTMLParser):
    def __init__(self, content):
        super().__init__()
        self.ids = set()
        self.links = []
        self.issues = []
        self.tags = Counter()
        self.classes = Counter()
        self.headings = set()
        self.body = {}
        self.primary = []
        self.in_primary = False
        self.images = []
        self.content = content
        self.feed(content)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags[tag] += 1
        self.classes.update(attrs.get('class', '').split())
        if tag == 'body':
            self.body = attrs
        if tag == 'svg' and 'icon' in attrs.get('class', '').split():
            if attrs.get('aria-hidden') != 'true' or attrs.get('focusable') != 'false':
                self.issues.append('Decorative icon must be hidden from assistive technology and unfocusable')
            if attrs.get('viewbox') != '0 0 24 24' or attrs.get('stroke') != 'currentColor':
                self.issues.append('Icon uses inconsistent geometry or color')
        if tag == 'nav' and attrs.get('aria-label') == 'Primary navigation':
            self.in_primary = True
        if tag == 'a' and self.in_primary:
            self.primary.append(attrs)
        if tag in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6') and attrs.get('id'):
            self.headings.add(attrs['id'])
        if attrs.get('id'):
            if attrs['id'] in self.ids:
                self.issues.append('Duplicate ID: ' + attrs['id'])
            self.ids.add(attrs['id'])
        if tag == 'a' and attrs.get('name'):
            self.ids.add(attrs['name'])
        if tag == 'img':
            self.images.append(attrs)
            if not attrs.get('alt', '').strip() and attrs.get('role') != 'presentation':
                self.issues.append('Scientific image missing meaningful alt text')
        for key in ('href', 'src'):
            if attrs.get(key):
                self.links.append(attrs[key])

    def handle_endtag(self, tag):
        if tag == 'nav':
            self.in_primary = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, default=Path('_site'))
    parser.add_argument('--baseline-site', type=Path, help='Also preserve all prior page URLs and heading fragments')
    args = parser.parse_args()
    site = args.site.resolve()
    pages = {p.relative_to(site).as_posix(): Page(p.read_text(encoding='utf-8'))
             for p in sorted(site.rglob('*.html'))}
    if not pages:
        parser.exit(1, 'No rendered HTML. Build Jekyll first.\n')
    errors, counts = [], Counter()
    svg_ids = {}
    prefix, host = '/EECS351-project', 'eecs351-team.github.io'
    root = Path(__file__).resolve().parents[1]
    navigation = re.findall(r'^  url: (.+)$', (root / '_data/navigation.yml').read_text(encoding='utf-8'), re.M)
    expected_nav = [prefix + (path if path.startswith('/') else '/' + path) for path in navigation]
    for name, page in pages.items():
        errors.extend((name, issue) for issue in page.issues)
        for tag in ('html', 'head', 'body', 'main', 'h1'):
            if page.tags[tag] != 1:
                errors.append((name, f'Expected one {tag}, found {page.tags[tag]}'))
        for cls in ('research-header', 'research-footer', 'skip-link'):
            if page.classes[cls] != 1:
                errors.append((name, f'Shared shell component missing or duplicated: {cls}'))
        if page.body.get('data-site-shell') != 'research' or 'main-content' not in page.ids:
            errors.append((name, 'Page does not inherit the unified research shell'))
        if page.body.get('data-nav-section') not in ('overview', 'datasets', 'methods', 'results', 'reproducibility', 'team'):
            errors.append((name, 'Missing parent navigation section'))
        actual_nav = [link.get('href') for link in page.primary if 'repository-link' not in link.get('class', '')]
        if actual_nav != expected_nav:
            errors.append((name, 'Primary navigation differs from _data/navigation.yml'))
        for link in page.primary:
            if link.get('aria-current') == 'page' and link.get('href') not in (prefix + '/' + name, prefix + '/' if name == 'index.html' else ''):
                errors.append((name, 'aria-current=page used for a parent section'))
        if not any(link.get('aria-current') == 'page' or 'is-section' in link.get('class', '').split() for link in page.primary):
            errors.append((name, 'Active parent section not highlighted'))
        for required in (prefix + '/assets/css/research.css', prefix + '/assets/js/navigation.js'):
            if required not in page.links:
                errors.append((name, 'Missing shared asset', required))
        if any('just-the-docs' in link or re.search(r'/assets/(css/just-the-docs|js/(just-the-docs|search-data))', link) for link in page.links):
            errors.append((name, 'Removed theme asset is still referenced'))
        for raw in page.links:
            url = urlsplit(urljoin(f'https://{host}{prefix}/{name}', raw))
            if url.scheme not in ('http', 'https') or url.netloc != host:
                continue
            path = unquote(url.path)
            if path == prefix:
                path += '/'
            if not path.startswith(prefix + '/'):
                errors.append((name, raw, 'Outside project baseurl'))
                continue
            target = site / path[len(prefix) + 1:]
            if target.is_dir():
                target /= 'index.html'
            if not target.is_file():
                errors.append((name, raw, 'Missing target'))
                continue
            counts['internal_links_and_assets'] += 1
            if url.fragment and target.suffix == '.html':
                counts['fragment_links'] += 1
                if unquote(url.fragment) not in pages[target.relative_to(site).as_posix()].ids:
                    errors.append((name, raw, 'Missing fragment'))
            if url.fragment and target.suffix == '.svg':
                if target not in svg_ids:
                    try:
                        svg_ids[target] = {element.get('id') for element in ET.parse(target).iter() if element.get('id')}
                    except ET.ParseError:
                        errors.append((name, raw, 'Invalid SVG asset'))
                        svg_ids[target] = set()
                if unquote(url.fragment) not in svg_ids[target]:
                    errors.append((name, raw, 'Missing SVG symbol'))
                counts['icon_instances'] += 1
    # Every frontmatter-bearing public source must produce a page at its existing URL.
    sources = [root / 'index.md', root / 'search.md', *sorted((root / 'pages').rglob('*.md')),
               *sorted((root / 'docs').rglob('*.md'))]
    expected_pages = {source.relative_to(root).with_suffix('.html').as_posix()
                      for source in sources if source.read_text(encoding='utf-8').startswith('---\n')}
    for name in sorted(expected_pages):
        if name not in pages:
            errors.append((name, 'Public source URL missing'))
    for folder in ('src', 'tests', 'scripts', 'datasets', 'outputs', 'tmp', 'submission', '.bundle', '.venv', '.cache', '.python', '__pycache__', '.git', '.agents', '.codex', '.aws', 'node_modules', 'vendor'):
        if (site / folder).exists():
            errors.append((folder, 'Private source/runtime directory was published'))
    config = (root / '_config.yml').read_text(encoding='utf-8')
    for notice in ('assets/icons/LICENSE.txt', 'assets/icons/NOTICE.txt'):
        if not (site / notice).is_file():
            errors.append((notice, 'Local icon attribution missing'))
    if re.search(r'^(remote_theme|theme):', config, re.M):
        errors.append(('_config.yml', 'External theme dependency remains'))
    try:
        index = json.loads((site / 'assets/search-index.json').read_text(encoding='utf-8'))
        def html_path(url):
            path = url.removeprefix(prefix + '/')
            return path + 'index.html' if not path or path.endswith('/') else path
        indexed = {html_path(doc['url']) for doc in index}
        if indexed != set(pages) - {'search.html'}:
            errors.append(('search index', 'Public pages missing or duplicated', sorted(set(pages) - {'search.html'} - indexed)))
        if len(indexed) != len(index):
            errors.append(('search index', 'Duplicate document URLs'))
        if any('{%' in doc.get('text', '') or '{{' in doc.get('text', '') for doc in index):
            errors.append(('search index', 'Unrendered template code in search text'))
        if not {doc['url'] for doc in index}.issubset(pages['search.html'].links):
            errors.append(('search.html', 'No-JavaScript documentation index is incomplete'))
        counts['search_documents'] = len(index)
    except (OSError, ValueError, KeyError) as error:
        errors.append(('search index', str(error)))
    if args.baseline_site:
        for previous in sorted(args.baseline_site.rglob('*.html')):
            name = previous.relative_to(args.baseline_site).as_posix()
            if name not in pages:
                errors.append((name, 'Baseline URL removed'))
                continue
            original = Page(previous.read_text(encoding='utf-8'))
            for anchor in original.headings:
                counts['preserved_heading_fragments'] += 1
                if anchor not in pages[name].ids:
                    errors.append((name, anchor, 'Baseline heading fragment removed'))
    result = {'html_pages': len(pages), 'unified_shell_pages': sum(p.body.get('data-site-shell') == 'research' for p in pages.values()), **counts, 'errors': errors}
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
