"""Check tracked Markdown links, result coverage and byte integrity, without loading measurements."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tarfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'docs/contact/stage0'
CONFIG = json.loads((META / 'protocol.json').read_text(encoding='utf-8'))
BASE = CONFIG['base']
INDEX = 'results/README.md'


def tracked():
    names = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT)
    return {f.decode() for f in names.split(b'\0') if f}


def original():
    """SHA-256 of Git contents before cleanup, streamed without a checkout."""
    cmd = ['git', 'archive', '--format=tar', BASE, '--', *CONFIG['protected_roots']]
    hashes = {}
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode='r|') as archive:
            for entry in archive:
                if entry.isfile():
                    hashes[entry.name] = sha256(archive.extractfile(entry).read()).hexdigest()
        if proc.wait():
            raise SystemExit('Full history required. Check git fetch --unshallow.')
    return hashes


def markdown(text):
    """Omit code examples before checking Markdown destinations."""
    fence = None
    for line in text.splitlines():
        marker = re.match(r'^ {0,3}(\x60{3,}|~{3,})', line)
        if marker:
            if fence is None:
                fence = marker[1]
            elif marker[1].startswith(fence):
                fence = None
            continue
        if fence is None:
            yield re.sub(r'(\x60+).*?\1', '', line)


def destinations(text):
    for line in markdown(text):
        for match in re.finditer(r'\]\(\s*(?:<([^>]+)>|((?:[^\s()]|\([^()]*\))+))', line):
            yield match[1] or match[2]
        ref = re.match(r'^\s{0,3}\[[^]]+\]:\s*(<[^>]+>|\S+)', line)
        if ref:
            yield ref[1].strip('<>')
        yield from re.findall(r'<(?:a|img)\b[^>]*?\b(?:href|src)=["\x27]([^"\x27]+)', line)


def headings(text):
    seen = set()
    for line in text.splitlines():
        heading = re.match(r'^#{1,6}\s+(.+?)\s*#*\s*$', line)
        if heading:
            base = re.sub(r'[^\w -]', '', heading[1].lower()).replace(' ', '-')
            slug = base
            i = 0
            while slug in seen:
                i += 1
                slug = f'{base}-{i}'
            seen.add(slug)
    return seen


def check_docs(files, root=ROOT):
    directories = {str(parent) for name in files for parent in Path(name).parents}
    expected = {p for p in directories if p == 'results' or p.startswith('results/')}
    indexed, errors = set(), []
    links = 0
    docs = {name: (root / name).read_text(encoding='utf-8')
            for name in files if name.lower().endswith('.md') and (root / name).is_file()}
    for name, text in sorted(docs.items()):
        for raw in destinations(text):
            u = urlsplit(raw)
            if u.scheme or u.netloc:
                continue
            links += 1
            base = root / name
            target = base.parent / unquote(u.path) if u.path else base
            try:
                dest = target.resolve().relative_to(root).as_posix()
            except (ValueError, RuntimeError):
                errors.append(f'{name} -> {raw} outside checkout')
                continue
            if (dest not in files and dest not in directories) or not target.exists():
                errors.append(f'{name} -> {raw} missing')
            elif u.fragment and dest in docs and unquote(u.fragment) not in headings(docs[dest]):
                errors.append(f'{name} -> {raw} missing section')
        if name == INDEX:
            for line in markdown(text):
                cell = re.match(r'^\|\s*\[[^]]+\]\(([^)]+)\)\s*\|', line)
                if cell and line.count('|') >= 5:
                    path = (root / name).parent / unquote(cell[1])
                    if path.is_dir() and path.resolve().is_relative_to(root):
                        indexed.add(path.resolve().relative_to(root).as_posix())
    errors.extend(f'No index row: {p}' for p in sorted(expected - indexed))
    print(f'{len(docs)} Markdown files, {links} relative links, '
          f'{len(indexed & expected)}/{len(expected)} result directories indexed')
    return errors


def compare(before, after):
    return [f'Changed, added or missing: {name}' for name in sorted(before.keys() | after.keys())
            if before.get(name) != after.get(name) and name != INDEX]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-base', action='store_true', help='require original collective history')
    parser.add_argument('--csv', type=Path, help='write before/after hashes outside the reference folders')
    args = parser.parse_args()
    files = tracked()
    errors = check_docs(files)
    with (META / 'baseline.sha256').open(encoding='utf-8') as f:
        before = {name: digest for digest, name in (s.rstrip('\n').split('  ', 1) for s in f)}
    if len(before) != CONFIG['expected_original_files'] or INDEX not in before:
        errors.append('Incomplete inventory')
    if args.compare_base:
        if original() != before:
            errors.append('Baseline inventory differs from Git tree')
        for ref in (CONFIG['initial_main'], BASE):
            if subprocess.run(['git', 'merge-base', '--is-ancestor', ref, 'HEAD'], cwd=ROOT).returncode:
                errors.append(f'Missing ancestor {ref}')
    after = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(files)
             if name.startswith(('data/', 'results/')) and (ROOT / name).is_file()}
    errors.extend(compare(before, after))
    if INDEX not in after:
        errors.append('Missing results index')
    if sha256((ROOT / 'docs/specs/contact.md').read_bytes()).hexdigest() != CONFIG['spec_sha256']:
        errors.append('Contact specification differs from protocol')
    if args.csv:
        dest = args.csv.resolve()
        if any(dest.is_relative_to(ROOT / top) for top in ('data', 'results')):
            parser.error('Write the audit outside data/ and results/')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(('path', 'before_sha256', 'after_sha256', 'match', 'index_exception'))
            for name in sorted(before.keys() | after.keys()):
                writer.writerow((name, before.get(name), after.get(name),
                                 before.get(name) == after.get(name), name == INDEX))
    same = sum(before[name] == after.get(name) for name in before if name != INDEX)
    print(f'SHA-256: {same}/{len(before)-1} unchanged (index excluded), reference {BASE[:7]}')
    if errors:
        raise SystemExit('\n'.join(errors))


if __name__ == '__main__':
    main()
