# -*- coding: utf-8 -*-

"""Tests of the Papyrus test slices."""

import lzma
import random
import zipfile

import pytest

from src.papyrus_scripts.utils.IO import PapyrusVersion
from tests import papyrus_slices as ps

LINKS = ps.load_links()
TABLE = ps.load_slice_table()
FILES = ps.unique_files(LINKS)
SLICED = {sha: (ftype, entry, versions) for sha, (ftype, entry, versions) in FILES.items()
          if ftype not in ps.WHOLE_FTYPES}
MEASURE = '`python -m tests.papyrus_slices measure --missing-only --write`'


def _describe(shas) -> str:
    return '\n'.join(f'  {SLICED[sha][1]["name"]} ({SLICED[sha][0]} of {", ".join(SLICED[sha][2])}, {sha})'
                     for sha in shas)


def test_every_revision_is_known_to_aliases():
    canonical = [key for key in LINKS if key.count('.') == 2]
    unknown = sorted(set(canonical) - set(ps.revisions(LINKS)))
    assert not unknown, (f'links.json has revision(s) {unknown} that aliases.json does not know, so they are '
                         'never sliced nor tested: update src/papyrus_scripts/utils/aliases.json.')


def test_every_sliced_file_has_a_size():
    missing = [sha for sha in SLICED if sha not in ps.SLICE_BYTES]
    assert not missing, (f'No slice size for {len(missing)} file(s) of links.json:\n{_describe(missing)}\n'
                         f'Run {MEASURE} and commit tests/data/slice_bytes.json.')


def test_sizes_are_valid():
    wrong = []
    for sha, nbytes in ps.SLICE_BYTES.items():
        if sha not in SLICED:
            continue
        ftype, entry, _ = SLICED[sha]
        cap = min(ps.measure_cap(ftype), entry['size'])
        if not isinstance(nbytes, int) or nbytes <= 0:
            wrong.append(f'{entry["name"]}: {nbytes!r} bytes, not a positive integer')
        elif nbytes % ps.STEP and nbytes != entry['size']:
            wrong.append(f'{entry["name"]}: {nbytes} bytes, neither a multiple of {ps.STEP} nor the whole file')
        elif nbytes > cap:
            wrong.append(f'{entry["name"]}: {nbytes} bytes, more than the {cap} measured from')
    assert not wrong, 'Invalid slice size(s):\n  ' + '\n  '.join(wrong) + f'\nMeasure them again: {MEASURE}.'


def test_entries_describe_their_file():
    wrong = [f'{sha}: says {entry.get("ftype")}, links.json {SLICED[sha][0]}'
             for sha, entry in TABLE['files'].items() if sha in SLICED and entry.get('ftype') != SLICED[sha][0]]
    assert not wrong, 'slice_bytes.json entries of the wrong file type:\n  ' + '\n  '.join(wrong)


def test_no_stale_sizes():
    stale = [f'{entry.get("name")} ({sha})' for sha, entry in TABLE['files'].items()
             if sha not in SLICED and not entry.get('unpublished')]
    assert not stale, ('tests/data/slice_bytes.json has sizes for files no revision of links.json ships:\n  '
                       + '\n  '.join(stale) + '\nRemove them, or mark a release not yet published "unpublished".')


def test_unsorted_marks_only_sorted_types():
    wrong = [sha for sha, entry in TABLE['files'].items()
             if 'unsorted' in entry and entry.get('ftype') not in ps.SORTED_KEYS]
    assert not wrong, f'"unsorted" only applies to the file types of SORTED_KEYS: {wrong}'


def test_table_round_trips(tmp_path):
    path = tmp_path / 'slice_bytes.json'
    ps.write_slice_table(TABLE, path)
    assert ps.load_slice_table(path) == TABLE
    assert path.read_bytes() == ps.SLICE_TABLE_FILE.read_bytes()


def test_merge_keeps_larger_shared_sizes():
    sha = next(iter(SLICED))
    ftype, entry, versions = SLICED[sha]
    table = {'files': {sha: {'bytes': 10 * ps.STEP, 'ftype': ftype, 'name': entry['name'],
                             'versions': versions[:1], 'measured': '2000-01-01', 'unsorted': 'why'}}}
    partial = ps.merge_measured(table, {sha: ps.STEP}, LINKS, partial=True)['files'][sha]
    assert partial['bytes'] == 10 * ps.STEP and partial['versions'] == versions and partial['unsorted'] == 'why'
    full = ps.merge_measured(table, {sha: ps.STEP}, LINKS, partial=False)['files'][sha]
    assert full['bytes'] == ps.STEP and 'unpublished' not in full


def test_revisions_missing_sizes():
    assert ps.revisions_missing_sizes(LINKS) == []
    no_mold2 = {sha: n for sha, n in ps.SLICE_BYTES.items() if SLICED.get(sha, ('',))[0] != '2D_mold2'}
    assert ps.revisions_missing_sizes(LINKS, no_mold2) == ps.revisions(LINKS)  # every revision has one
    papyrus_pp = ps.download._iter_entries(LINKS['2024.09.2']['papyrus++'])[0]['sha256']
    one_less = {sha: n for sha, n in ps.SLICE_BYTES.items() if sha != papyrus_pp}
    assert ps.revisions_missing_sizes(LINKS, one_less) == ['2024.09.2']


@pytest.mark.parametrize(('name', 'ftype'), [
    ('README.txt', 'readme'),
    ('05.7_additional_files.zip', 'requirements'),
    ('LICENSE.txt', 'requirements'),
    ('data_types.json', 'requirements'),
    ('05.7_combined_set_protein_targets.tsv.xz', 'proteins'),
    ('05.7++_combined_set_without_stereochemistry.tsv.xz', 'papyrus++'),
    ('05.7_combined_set_without_stereochemistry.tsv.xz', '2D_papyrus'),
    ('05.7_combined_set_with_stereochemistry.tsv.xz', '3D_papyrus'),
    ('05.7_combined_2D_set_without_stereochemistry.sd.xz', '2D_structures'),
    ('05.7_combined_3D_set_with_stereochemistry.sd.xz', '3D_structures'),
    ('05.7_combined_2D_moldescs_mold2.tsv.xz', '2D_mold2'),
    ('05.7_combined_2D_moldescs_CDDDs.tsv.xz', '2D_cddd'),
    ('05.7_combined_2D_moldescs_mordred2D.tsv.xz', '2D_mordred'),
    ('05.7_combined_3D_moldescs_mordred3D.tsv.xz', '3D_mordred'),
    ('05.7_combined_2D_moldescs_ECFP6.tsv.xz', '2D_fingerprint'),
    ('05.7_combined_3D_moldescs_E3FP.tsv.xz', '3D_fingerprint'),
    ('05.4_combined_prot_embeddings_unirep.tsv.xz', 'proteins_unirep'),
    ('05.7_combined_protdescs_unirep.tsv.xz', 'proteins_unirep'),
    ('05.7_combined_protdescs_ProDEC.tsv.xz', 'proteins_prodec'),
    ('notes.txt', None),
])
def test_infer_ftype(name, ftype):
    assert ps.infer_ftype(name) == ftype


def test_infer_ftype_knows_every_file_of_links():
    wrong = [(entry['name'], ftype, ps.infer_ftype(entry['name'])) for ftype, entry, _ in FILES.values()
             if ps.infer_ftype(entry['name']) != ftype]
    assert not wrong


def test_local_release(tmp_path):
    for ftype, entry, versions in FILES.values():
        if '2024.09.2' in versions and ftype != 'requirements':
            (tmp_path / entry['name'].replace('05.7', '05.9')).write_bytes(b'x')
    with zipfile.ZipFile(tmp_path / '05.9_additional_files.zip', 'w') as zh:
        zh.writestr('data_size.json', '{}')
    links, old_fmt = ps.local_release(tmp_path, '2031.01.1')
    assert old_fmt == '05.9'
    assert set(links['2031.01.1']) == set(LINKS['2024.09.2'])
    entry = links['2031.01.1']['2D_mold2']
    assert entry['size'] == 1 and entry['url'] == str((tmp_path / entry['name']).resolve())
    with ps.registered_version('2031.01.1', old_fmt):
        assert ps.revisions(links) == ['2031.01.1']
        assert PapyrusVersion(version='2031.01.1').version_old_fmt == '05.9'
    with pytest.raises(ValueError, match='No Papyrus version'):
        PapyrusVersion(version='2031.01.1')
    (tmp_path / 'notes.txt').write_bytes(b'x')
    with pytest.raises(ValueError, match='notes.txt'):
        ps.local_release(tmp_path, '2031.01.1')


def test_fetch_local_file(tmp_path):
    path = tmp_path / 'file.xz'
    path.write_bytes(b'0123456789')
    assert ps.fetch(None, str(path), 4) == b'0123'
    assert ps.fetch(None, str(path)) == b'0123456789'


TSV = (b'id\tnote\tvalue\n'
       b'a\tplain\t1\n'
       b'b\t"two\nlines"\t2\n'
       b'c\t"say ""hi""\nthen\nleave"\t3\n'
       b'd\t"unfinished\n')


def test_record_ends_tsv_quotes():
    ends = ps.record_ends(TSV, sd=False)
    records = [TSV[start:end] for start, end in zip([TSV.index(b'\n') + 1, *ends], ends, strict=False)]
    assert records == [b'a\tplain\t1\n', b'b\t"two\nlines"\t2\n', b'c\t"say ""hi""\nthen\nleave"\t3\n']


def test_trim_tsv_prefix():
    text, records = ps.trim(TSV, sd=False, complete=False)
    assert records == 3 and text.endswith(b'leave"\t3\n')
    assert ps.trim(b'id\tnote\n', sd=False, complete=False) == (b'id\tnote\n', 0)
    assert ps.trim(b'id\tno', sd=False, complete=False) == (b'', 0)


def test_trim_complete_without_final_newline():
    text = b'id\tvalue\na\t1\nb\t2'
    assert ps.trim(text, sd=False, complete=True) == (text, 2)
    assert ps.trim(text + b'\n', sd=False, complete=True) == (text + b'\n', 2)
    sd = b'mol1\nM  END\n$$$$\nmol2\nM  END\n$$$$'
    assert ps.trim(sd, sd=True, complete=True) == (sd, 2)


def test_trim_sd():
    sd = b'mol1\nM  END\n> <id>\nA\n\n$$$$\nmol2\nM  END\n$$$$\nmol3\nM  E'
    text, records = ps.trim(sd, sd=True, complete=False)
    assert records == 2 and text == sd[:sd.rindex(b'$$$$') + 5]
    assert ps.trim(b'mol1\nM  END\n$$$', sd=True, complete=False) == (b'', 0)


def test_decompress_steps_stops_at_the_end():
    data = random.Random(0).randbytes(3 * ps.STEP)  # noqa: S311 - incompressible
    raw = lzma.compress(data)
    text, steps, complete = ps.decompress_steps(raw)
    assert complete and text == data and steps[-1][0] == len(raw) and len(steps) > 3
    text, steps, complete = ps.decompress_steps(raw[:ps.STEP])
    assert not complete and data.startswith(text) and steps == [(ps.STEP, len(text))]


@pytest.fixture(scope='module')
def installed():
    """The installed slices."""
    return ps.install_slices()


@pytest.mark.slices
@pytest.mark.parametrize('version', ps.revisions())
def test_installed_slices_are_sorted_by_molecule(version, installed):
    unsorted = ps.unsorted_files(TABLE)
    wrong = []
    for ftype, column in ps.SORTED_KEYS.items():
        if ftype not in LINKS[version]:
            continue
        entry = ps.download._iter_entries(LINKS[version][ftype])[0]
        if entry['sha256'] in unsorted:
            continue
        frame = ps.installed_parquet(installed, version, entry['name'])
        where = ps.order_break(frame.select(column).collect().to_series())
        if where:
            wrong.append(f'{entry["name"]} by {column}: {where}')
    assert not wrong, (f'Slices of {version} out of molecule order, so they may not join:\n  ' + '\n  '.join(wrong)
                       + '\nIf a file is known to be unsorted, give its entry in tests/data/slice_bytes.json '
                       'an "unsorted" reason.')


def test_cleanup_removes_only_what_was_added(tmp_path, monkeypatch):
    registered = []
    monkeypatch.setattr(ps.atexit, 'register', registered.append)
    monkeypatch.setattr(ps, '_watched', set())
    (tmp_path / 'kept.xz').write_text('original')
    (tmp_path / 'old').mkdir()
    ps.remove_new_files_at_exit(tmp_path)
    ps.remove_new_files_at_exit(tmp_path)  # watched once per run
    (tmp_path / 'kept.parquet').write_text('converted')
    (tmp_path / 'old' / 'new.parquet').write_text('converted')
    (tmp_path / 'new' / 'deeper').mkdir(parents=True)
    (tmp_path / 'new' / 'deeper' / 'file').write_text('x')
    assert len(registered) == 1
    registered[0]()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*')) == ['kept.xz', 'old']
