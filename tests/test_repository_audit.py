"""Negative controls for the repository audit. No experiment or network input."""
import pytest

from tools.check_repo import INDEX, check_docs, compare, destinations


def fixture(root):
    (root / 'results' / 'nested').mkdir(parents=True)
    (root / 'results' / 'nested' / 'x y.csv').write_text('v\n0\n')
    (root / INDEX).write_text(
        '| [results](./) | index | current | none |\n'
        '| [nested](nested/) | values | current | accepted |\n'
        '[table](nested/x%20y.csv)\n', encoding='utf-8')
    (root / 'README.md').write_text(
        '# Пример\n[OK](#пример)\n[External](https://example.com)\n'
        '[Index](results/README.md)\n', encoding='utf-8')
    return {'README.md', INDEX, 'results/nested/x y.csv'}


def test_only_index_is_an_exception():
    before = {INDEX: 'original', 'data/a': 'a', 'results/b': 'b'}
    assert not compare(before, {**before, INDEX: 'new'})
    after = {INDEX: 'new', 'results/b': 'changed', 'results/c': 'added'}
    assert len(compare(before, after)) == 3


def test_index_requires_a_directory_row(tmp_path):
    files = fixture(tmp_path)
    assert check_docs(files, tmp_path) == []
    (tmp_path / INDEX).write_text('| [root](./) | a | b | c |\n[link](nested/)\n')
    assert check_docs(files, tmp_path) == ['No index row: results/nested']


@pytest.mark.parametrize('bad', ['not-tracked', '#missing', '../outside', 'missing.png'])
def test_bad_relative_destination(tmp_path, bad):
    files = fixture(tmp_path)
    (tmp_path / 'not-tracked').write_text('')
    (tmp_path / 'README.md').write_text(f'![bad]({bad})')
    errors = check_docs(files, tmp_path)
    assert len(errors) == 1 and bad in errors[0]


def test_examples_not_treated_as_links():
    text = '~~~bash\n[a](no)\n~~~\n[real]: x.md\n<img src="image.png">'
    assert list(destinations(text)) == ['x.md', 'image.png']
