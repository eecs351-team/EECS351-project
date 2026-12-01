"""Validate generated research pages and their project-subpath links without network access."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


class Page(HTMLParser):
    def __init__(self, content):
        super().__init__()
        self.ids = set()
        self.links = []
        self.issues = []
        self.feed(content)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get('id'):
            if attrs['id'] in self.ids:
                self.issues.append('Duplicate ID: ' + attrs['id'])
            self.ids.add(attrs['id'])
        if tag == 'a' and attrs.get('name'):
            self.ids.add(attrs['name'])
        if tag == 'img' and 'alt' not in attrs:
            self.issues.append('Image missing alt text')
        for key in ('href', 'src'):
            if attrs.get(key):
                self.links.append(attrs[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, default=Path('_site'))
    args = parser.parse_args()
    site = args.site.resolve()
    pages = {p.relative_to(site).as_posix(): Page(p.read_text(encoding='utf-8'))
             for p in sorted(site.rglob('*.html'))}
    if not pages:
        parser.exit(1, 'No rendered HTML. Build Jekyll first.\n')
    errors, counts = [], Counter()
    prefix, host = '/EECS351-project', 'eecs351-team.github.io'
    for name, page in pages.items():
        errors.extend((name, issue) for issue in page.issues)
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
    for name in ('pages/background.html', 'pages/classification.html', 'pages/progress.html',
                 'pages/references.html', 'docs/task1.html', 'docs/task2.html', 'docs/task3.html', 'docs/rajuface.html'):
        if name not in pages:
            errors.append((name, 'Legacy URL missing'))
    for folder in ('src', 'tests', 'scripts', 'datasets', 'outputs', 'tmp', '.venv', '.cache', '.python'):
        if (site / folder).exists():
            errors.append((folder, 'Private source/runtime directory was published'))
    result = {'html_pages': len(pages), **counts, 'errors': errors}
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
