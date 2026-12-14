# -*- coding: utf-8 -*-

"""Small, real Papyrus data for the tests: the first bytes of every file of every revision.

    python -m tests.papyrus_slices           # download and install the slices
    python -m tests.papyrus_slices download  # only download them
    python -m tests.papyrus_slices measure --missing-only --write  # measure new files

PAPYRUS_SLICE_CACHE and PAPYRUS_SLICE_ROOT set where slices are kept and installed.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import copy
import datetime
import hashlib
import io
import json
import lzma
import os
import re
import shutil
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import requests

from src.papyrus_scripts import download
from src.papyrus_scripts.utils.IO import PapyrusVersion, new_session

LINKS_FILE = Path(__file__).resolve().parent.parent / 'src' / 'papyrus_scripts' / 'utils' / 'links.json'
#: Slice size of each file, by sha256.
SLICE_TABLE_FILE = Path(__file__).resolve().parent / 'data' / 'slice_bytes.json'

#: Small files, taken whole.
WHOLE_FTYPES = frozenset({'readme', 'requirements', 'license', 'proteins'})
BIOACTIVITY_FTYPES = frozenset({'papyrus++', '2D_papyrus', '3D_papyrus'})
#: Largest prefix
MAX_BYTES = 25 * 2 ** 20
#: Prefixes are multiples of this
STEP = 64 * 2 ** 10
#: Rows and molecules test_reader_real_data reads.
SAMPLE_SIZE = 100
#: Protein targets whose descriptors test_reader_real_data reads.
PROTEIN_SAMPLE_SIZE = 5
#: xz preset of the re-packed slices.
_PRESET = 3

#: Sort key of the files sorted by molecule
SORTED_KEYS = {
    **{ftype: 'connectivity' for ftype in ('papyrus++', '2D_papyrus', '2D_structures', '2D_mold2', '2D_cddd',
                                           '2D_mordred', '2D_fingerprint')},
    **{ftype: 'InChIKey' for ftype in ('3D_structures', '3D_mordred', '3D_fingerprint')},
}
#: Columns the tests rely on
REQUIRED_COLUMNS = {
    **{ftype: ('Activity_ID', 'Quality', 'source', 'target_id', 'accession', 'InChIKey', 'pchembl_value',
               'type_IC50', 'type_EC50', 'type_KD', 'type_Ki') for ftype in BIOACTIVITY_FTYPES},
    'proteins': ('target_id', 'Organism', 'Classification'),
}


def load_slice_table(path: Path | None = None) -> dict:
    """Load slice_bytes.json."""
    with open(path or SLICE_TABLE_FILE, encoding='utf-8') as fh:
        return json.load(fh)


def write_slice_table(table: dict, path: Path | None = None) -> None:
    """Write *table* as slice_bytes.json, one file per line."""
    lines = ['{']
    for key, value in table.items():
        if key == 'files':
            continue
        if isinstance(value, list):
            lines += [f'  {json.dumps(key)}: [', *(f'    {json.dumps(item)},' for item in value)]
            lines[-1] = lines[-1].rstrip(',')
            lines.append('  ],')
        else:
            lines.append(f'  {json.dumps(key)}: {json.dumps(value)},')
    lines.append('  "files": {')
    lines += [f'    {json.dumps(sha)}: {json.dumps(entry)},' for sha, entry in table['files'].items()]
    lines[-1] = lines[-1].rstrip(',')
    lines += ['  }', '}', '']
    (path or SLICE_TABLE_FILE).write_text('\n'.join(lines), encoding='utf-8', newline='\n')


#: Compressed bytes taken from each sliced file, by sha256.
SLICE_BYTES: dict[str, int] = {sha: entry['bytes'] for sha, entry in load_slice_table()['files'].items()}


def unsorted_files(table: dict | None = None) -> dict[str, str]:
    """Files known not to be sorted by their key: sha256 -> why."""
    table = load_slice_table() if table is None else table
    return {sha: entry['unsorted'] for sha, entry in table['files'].items() if 'unsorted' in entry}


#: Default home of the downloaded slices
CLI_HOME = Path.home() / '.cache' / 'papyrus-test-slices'
_run_dir: Path | None = None


def _temporary_dir() -> Path:
    """Folder for this run's installed slices, deleted when the run ends."""
    global _run_dir
    if _run_dir is None:
        _run_dir = Path(tempfile.mkdtemp(prefix='papyrus-test-slices-'))
        atexit.register(shutil.rmtree, _run_dir, ignore_errors=True)
    return _run_dir


def slice_cache() -> Path:
    """Folder of the downloaded slices, kept between runs."""
    return Path(os.environ.get('PAPYRUS_SLICE_CACHE') or CLI_HOME / 'cache')


def slice_root() -> Path:
    """Papyrus data root the slices are installed into."""
    return Path(os.environ.get('PAPYRUS_SLICE_ROOT') or _temporary_dir() / 'root')


_watched: set[Path] = set()


def remove_new_files_at_exit(folder: Path) -> None:
    """Delete at exit whatever is added to *folder* from now on."""
    folder = Path(folder).resolve()
    if folder in _watched:
        return
    _watched.add(folder)
    before = set(folder.rglob('*')) if folder.is_dir() else set()

    def cleanup() -> None:
        if not folder.is_dir():
            return
        # Files before their folders
        for path in sorted(set(folder.rglob('*')) - before, reverse=True):
            try:
                if path.is_dir():
                    if not any(path.iterdir()):
                        path.rmdir()
                else:
                    path.unlink(missing_ok=True)
            except OSError:  # still open
                pass

    atexit.register(cleanup)


def load_links() -> dict:
    with open(LINKS_FILE, encoding='utf-8') as fh:
        return json.load(fh)


def revisions(links: dict | None = None) -> list[str]:
    """Every revision of links.json, oldest first."""
    links = load_links() if links is None else links
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return [pv.version for pv in download._resolve_versions('all', links, all_revisions=True)]


def _entries(links: dict):
    """Yield (version, ftype, entry) for every file of every revision."""
    for version in revisions(links):
        for ftype, data in links[version].items():
            if ftype.startswith('__'):
                continue
            for entry in download._iter_entries(data):
                yield version, ftype, entry


def unique_files(links: dict) -> dict[str, tuple[str, dict, list[str]]]:
    """Every distinct file of links.json: sha256 -> (ftype, entry, versions shipping it)."""
    files: dict[str, tuple[str, dict, list[str]]] = {}
    for version, ftype, entry in _entries(links):
        sha = entry['sha256']
        if sha not in files:
            files[sha] = (ftype, entry, [])
        files[sha][2].append(version)
    return files


def revisions_missing_sizes(links: dict | None = None, sizes: dict[str, int] | None = None) -> list[str]:
    """Revisions with a sliced file that has no size in *sizes* (default SLICE_BYTES)."""
    links = load_links() if links is None else links
    sizes = SLICE_BYTES if sizes is None else sizes
    missing = {version for version, ftype, entry in _entries(links)
               if ftype not in WHOLE_FTYPES and entry['sha256'] not in sizes}
    return [version for version in revisions(links) if version in missing]


def _is_sd(name: str) -> bool:
    return name.lower().endswith('.sd.xz')


def fetch(session: requests.Session, url: str, nbytes: int | None = None, attempts: int = 4) -> bytes:
    """Return the first *nbytes* of *url*, or all of it; *url* may be a local path."""
    if not url.startswith(('http://', 'https://')):
        with open(url, 'rb') as fh:
            return fh.read(nbytes or -1)
    for attempt in range(attempts):
        try:
            headers = {'Range': f'bytes=0-{nbytes - 1}'} if nbytes else {}
            with session.get(url, stream=True, timeout=(10, 60), headers=headers) as res:
                res.raise_for_status()
                data = bytearray()
                for chunk in res.iter_content(chunk_size=STEP):
                    data += chunk
                    # The range may be ignored
                    if nbytes and len(data) >= nbytes:
                        break
            return bytes(data[:nbytes] if nbytes else data)
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2 ** attempt)
    raise AssertionError('unreachable')


def decompress_steps(raw: bytes) -> tuple[bytes, list[tuple[int, int]], bool]:
    """Decompress an xz prefix by STEP: (text, (bytes in, bytes out) per step, ended)."""
    decompressor = lzma.LZMADecompressor()
    out = bytearray()
    steps = []
    for start in range(0, len(raw), STEP):
        out += decompressor.decompress(raw[start:start + STEP])
        steps.append((min(start + STEP, len(raw)), len(out)))
        if decompressor.eof:
            break
    return bytes(out), steps, decompressor.eof


def record_ends(text: bytes, sd: bool) -> list[int]:
    """Offset just past each complete record of *text* (the TSV header is not one)."""
    ends = []
    if sd:
        start = 0
        while (found := text.find(b'$$$$', start)) != -1:
            newline = text.find(b'\n', found)
            if newline == -1:
                break
            ends.append(newline + 1)
            start = newline + 1
        return ends
    # Newlines within quotes do not end a record
    import numpy as np
    data = np.frombuffer(text, dtype=np.uint8)
    newlines = np.flatnonzero(data == ord('\n'))
    quotes = np.flatnonzero(data == ord('"'))
    outside = newlines[np.searchsorted(quotes, newlines) % 2 == 0]
    return (outside[1:] + 1).tolist()  # the first one ends the header


def trim(text: bytes, sd: bool, complete: bool) -> tuple[bytes, int]:
    """Cut *text* back to its last complete record: (text, records)."""
    ends = record_ends(text, sd)
    start = ends[-1] if ends else (0 if sd else text.find(b'\n') + 1)
    if complete:
        # The last record may lack a newline
        return text, len(ends) + (1 if text[start:].strip() else 0)
    return text[:start], len(ends)


def build_slice_cache(cache_dir: Path | None = None, sizes: dict[str, int] | None = None,
                      links: dict | None = None, keep_raw: bool = False, verbose: bool = True) -> Path:
    """Download the missing slices into *cache_dir*."""
    cache_dir = slice_cache() if cache_dir is None else Path(cache_dir)
    sizes = SLICE_BYTES if sizes is None else sizes
    links = load_links() if links is None else links
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = new_session()
    files = unique_files(links)
    missing = [sha for sha, (ftype, _, _) in files.items() if ftype not in WHOLE_FTYPES and sha not in sizes]
    if missing:
        raise KeyError(f'No slice size for {len(missing)} file(s) of links.json, e.g. '
                       f'{files[missing[0]][1]["name"]}: run '
                       '`python -m tests.papyrus_slices measure --missing-only --write`.')
    for number, (sha, (ftype, entry, _)) in enumerate(files.items(), 1):
        whole = ftype in WHOLE_FTYPES or sizes[sha] >= entry['size']
        wanted = entry['size'] if whole else sizes[sha]
        meta_file = cache_dir / f'{sha}.json'
        if meta_file.is_file() and json.loads(meta_file.read_text())['source_bytes'] == wanted \
                and (not keep_raw or (cache_dir / 'raw' / sha).is_file()):
            continue
        if verbose:
            print(f'[{number}/{len(files)}] {entry["name"]}: {wanted / 2 ** 20:.2f} MB', flush=True)
        kept = cache_dir / 'raw' / sha
        if kept.is_file() and (kept.stat().st_size >= wanted if not whole else kept.stat().st_size == wanted):
            raw = kept.read_bytes()[:wanted]  # already downloaded
        else:
            raw = fetch(session, entry['url'], None if whole else wanted)
        if whole and hashlib.sha256(raw).hexdigest() != sha:
            raise OSError(f'SHA256 mismatch for {entry["name"]}')
        if keep_raw and not (kept.is_file() and kept.stat().st_size >= len(raw)):
            kept.parent.mkdir(exist_ok=True)
            kept.write_bytes(raw)
        records = None
        if entry['name'].lower().endswith('.xz'):
            text, _, complete = decompress_steps(raw)
            text, records = trim(text, _is_sd(entry['name']), complete)
            if not whole:
                raw = lzma.compress(text, preset=_PRESET)
        (cache_dir / sha).write_bytes(raw)
        meta_file.write_text(json.dumps({
            'name': entry['name'], 'ftype': ftype, 'source_bytes': wanted, 'records': records,
            'sha256': hashlib.sha256(raw).hexdigest(), 'size': len(raw),
        }))
    return cache_dir


def _sliced_data_size(original: bytes, version_files: dict, metas: dict[str, dict]) -> bytes:
    """data_size.json with the slices' row counts."""
    sizes = json.loads(original)
    for ftype, data in version_files.items():
        key = download._SIZE_KEY_BY_FTYPE.get(ftype)
        if key is None or ftype.startswith('__'):
            continue
        records = metas[download._iter_entries(data)[0]['sha256']]['records']
        for name in (key, 'papyrus++' if ftype == 'papyrus++' else None):
            if name in sizes:
                sizes[name] = records
    return json.dumps(sizes, indent=4).encode()


def _store_derived(cache_dir: Path, content: bytes) -> tuple[str, Path]:
    sha = hashlib.sha256(content).hexdigest()
    path = cache_dir / 'derived' / sha
    path.parent.mkdir(exist_ok=True)
    if not path.is_file():
        path.write_bytes(content)
    return sha, path


def sliced_links(cache_dir: Path | None = None, links: dict | None = None) -> dict:
    """links.json pointing at the slices, with their sizes and sha256."""
    cache_dir = slice_cache() if cache_dir is None else Path(cache_dir)
    links = load_links() if links is None else links
    metas = {sha: json.loads((cache_dir / f'{sha}.json').read_text()) for sha in unique_files(links)}
    sliced = {}
    for version in revisions(links):
        sliced[version] = copy.deepcopy(links[version])
        for ftype, data in sliced[version].items():
            if ftype.startswith('__'):
                continue
            for entry in download._iter_entries(data):
                meta = metas[entry['sha256']]
                path = cache_dir / entry['sha256']
                content = None
                if entry['name'] == 'data_size.json':
                    content = _sliced_data_size(path.read_bytes(), links[version], metas)
                elif entry['name'].lower().endswith('.zip'):
                    buffer = io.BytesIO()
                    with zipfile.ZipFile(path) as source, zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zh:
                        for item in source.infolist():
                            member = source.read(item)
                            if Path(item.filename).name == 'data_size.json':
                                member = _sliced_data_size(member, links[version], metas)
                            zh.writestr(item, member)
                    content = buffer.getvalue()
                if content is not None:
                    sha, path = _store_derived(cache_dir, content)
                    entry.update(url=str(path), sha256=sha, size=len(content))
                else:
                    entry.update(url=str(path), sha256=meta['sha256'], size=meta['size'])
    return sliced


class _LocalResponse:
    """Minimal requests.Response for a local file."""

    def __init__(self, path: str, headers: dict | None):
        self._path = Path(path)
        self._offset = 0
        self.status_code = 200
        ranged = (headers or {}).get('Range')
        if ranged:
            self._offset = int(ranged.split('=')[1].split('-')[0])
            self.status_code = 206

    def raise_for_status(self) -> None:
        if not self._path.is_file():
            raise requests.HTTPError(f'404: {self._path}', response=self)

    def iter_content(self, chunk_size: int = STEP):
        with open(self._path, 'rb') as fh:
            fh.seek(self._offset)
            while chunk := fh.read(chunk_size):
                yield chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


class _LocalSession:
    def get(self, url, headers=None, **kwargs) -> _LocalResponse:
        return _LocalResponse(url, headers)


def _fingerprint(sliced: dict) -> str:
    return hashlib.sha256(json.dumps(sliced, sort_keys=True).encode()).hexdigest()


def install_slices(root: Path | None = None, cache_dir: Path | None = None,
                   versions: list[str] | None = None, sizes: dict[str, int] | None = None,
                   links: dict | None = None) -> Path:
    """Install the slices of *versions* (default all) under *root*."""
    root = slice_root() if root is None else Path(root)
    cache_dir = slice_cache() if cache_dir is None else Path(cache_dir)
    links = load_links() if links is None else links
    versions = revisions(links) if versions is None else versions
    build_slice_cache(cache_dir, sizes, links)
    sliced = sliced_links(cache_dir, links)
    marker = root / 'papyrus' / 'slices.json'
    fingerprint = _fingerprint(sliced)
    installed: list[str] = []
    if marker.is_file():
        state = json.loads(marker.read_text())
        if state['fingerprint'] == fingerprint:
            installed = state['versions']
        else:  # other slices: start over
            shutil.rmtree(root / 'papyrus')
    elif (root / 'papyrus').exists() and any((root / 'papyrus').iterdir()):
        raise FileExistsError(f'{root / "papyrus"} holds data that are not test slices; '
                              'set PAPYRUS_SLICE_ROOT to an empty folder.')
    todo = [version for version in versions if version not in installed]
    if not todo:
        return root
    pystow_home = os.environ.get('PYSTOW_HOME')
    try:
        with patch.object(download, 'get_papyrus_links', return_value=sliced), \
                patch.object(download, 'new_session', return_value=_LocalSession()):
            download.download_papyrus(
                outdir=root, version=todo, nostereo=True, stereo=True, only_pp=False,
                structures=True, descriptors='all', progress=False, disk_margin=0,
                update_links=False, all_revisions=True,
            )
    finally:  # download_papyrus sets PYSTOW_HOME
        if pystow_home is None:
            os.environ.pop('PYSTOW_HOME', None)
        else:
            os.environ['PYSTOW_HOME'] = pystow_home
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({'fingerprint': fingerprint, 'versions': sorted(set(installed) | set(todo))}))
    return root


def installed_parquet(root: Path, version: str, name: str):
    """Lazily scan the installed Parquet file of *name*."""
    import polars as pl
    found = list((root / 'papyrus' / version).rglob(name.replace('.xz', '.parquet')))
    if len(found) != 1:
        raise FileNotFoundError(f'{name} of {version} is not installed under {root}')
    return pl.scan_parquet(found[0])


def order_break(keys) -> str | None:
    """Where the polars Series *keys* first goes down, as text; None if sorted."""
    if keys.is_sorted():
        return None
    row = int((keys.shift(-1) < keys).fill_null(False).arg_true()[0])
    return f'row {row}: {keys[row]} > {keys[row + 1]}'


def _name_patterns() -> dict[str, str]:
    """File-name pattern of each file type."""
    from src.papyrus_scripts import reader
    patterns = {
        'readme': r'README\.txt',
        # Older releases ship these instead of the zip
        'requirements': r'\d+\.\d+_additional_files\.zip|LICENSE\.txt|data_types\.json|data_size\.json',
        'proteins': r'\d+\.\d+_combined_set_protein_targets\.tsv.*',
    }
    for tag, stereo, ftype in ((r'\+\+', 'without', 'papyrus++'), ('', 'without', '2D_papyrus'),
                               ('', 'with', '3D_papyrus')):
        patterns[ftype] = rf'\d+\.\d+{tag}_combined_set_{stereo}_stereochemistry\.tsv.*'
    for dim, stereo in (('2', 'without'), ('3', 'with')):
        patterns[f'{dim}D_structures'] = rf'\d+\.\d+_combined_{dim}D_set_{stereo}_stereochemistry\.sd.*'
    for key, (_, _, dims) in reader._MOL_DESC_REGISTRY.items():
        for is3d in dims:
            patterns[f'{3 if is3d else 2}D_{key}'] = reader._resolve_mol_desc_pattern(key, is3d)[0]
    for pattern, _, ftype in reader._PROT_DESC_REGISTRY.values():
        patterns[ftype] = pattern
    return patterns


def infer_ftype(name: str) -> str | None:
    """The links.json file type of a file named *name*, or None if unknown."""
    found = [ftype for ftype, pattern in _name_patterns().items() if re.fullmatch(pattern, name)]
    if len(found) > 1:
        raise ValueError(f'{name} matches the file names of {", ".join(found)}')
    return found[0] if found else None


#: File types the measurement reads in every revision.
_MEASURED_FTYPES = ('proteins', 'papyrus++', '2D_papyrus', '3D_papyrus', '2D_structures', '2D_mold2', '2D_cddd',
                    '2D_mordred', '2D_fingerprint', 'proteins_unirep')


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        while chunk := fh.read(2 ** 20):
            digest.update(chunk)
    return digest.hexdigest()


def local_release(folder: Path, version: str) -> tuple[dict, str]:
    """links.json of an unpublished release in *folder*, and its old-style version."""
    folder = Path(folder)
    if not re.fullmatch(r'\d{4}\.\d{2}\.\d+', version):
        raise ValueError(f'--version must look like 2025.06.1, not {version!r}')
    if not folder.is_dir():
        raise ValueError(f'{folder} is not a folder')
    files: dict[str, list[dict]] = {}
    unknown = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.name.startswith('.'):
            continue
        ftype = infer_ftype(path.name)
        if ftype is None:
            unknown.append(path.name)
            continue
        files.setdefault(ftype, []).append({'name': path.name, 'url': str(path.resolve()),
                                            'size': path.stat().st_size, 'sha256': _file_sha256(path)})
    if unknown:
        raise ValueError(f'Not a Papyrus file name: {", ".join(unknown)} (in {folder}); '
                         'move them out or extend _name_patterns.')
    twice = [ftype for ftype, entries in files.items() if len(entries) > 1 and ftype != 'requirements']
    if twice:
        raise ValueError(f'More than one file of type {", ".join(twice)} in {folder}')
    absent = [ftype for ftype in ('requirements', *_MEASURED_FTYPES) if ftype not in files]
    if absent:
        raise ValueError(f'No file of type {", ".join(absent)} in {folder}')
    prefixes = {match.group(1) for entries in files.values() for entry in entries
                if (match := re.match(r'(\d+\.\d+)(?:\+\+)?_', entry['name']))}
    if len(prefixes) != 1:
        raise ValueError(f'The file names of {folder} should share one version prefix, not {sorted(prefixes)}')
    links = {version: {ftype: entries[0] if len(entries) == 1 else entries for ftype, entries in files.items()}}
    return links, prefixes.pop()


@contextlib.contextmanager
def registered_version(version: str, old_fmt: str):
    """Make an unpublished *version* known to PapyrusVersion."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            PapyrusVersion(version=version)
        known = True
    except ValueError:
        known = False
    if known:
        yield
        return
    import pandas as pd
    aliases = PapyrusVersion.aliases
    alias, revision = version.rsplit('.', 1)
    row = aliases.iloc[[-1]].assign(version=old_fmt, alias=alias, revision=revision)
    with patch.object(PapyrusVersion, 'aliases', pd.concat([aliases, row], ignore_index=True)):
        yield


#: Bytes measured from per file type
_MEASURE_CAPS = {**{ftype: MAX_BYTES for ftype in BIOACTIVITY_FTYPES}, '3D_papyrus': 60 * 2 ** 20,
                 'proteins_unirep': 12 * 2 ** 20, 'proteins_prodec': 12 * 2 ** 20}
_MEASURE_DEFAULT_CAP = 3 * 2 ** 20


def measure_cap(ftype: str) -> int:
    """Largest slice of a file of *ftype*."""
    return _MEASURE_CAPS.get(ftype, _MEASURE_DEFAULT_CAP)


def _rows_needed(root: Path, links: dict) -> tuple[dict[str, int], list[str], list[str]]:
    """Records each sliced file needs (by sha256), the unmet needs, and the problems."""
    import polars as pl

    from src.papyrus_scripts import reader
    from tests.papyrus_scenarios import MIN_ROWS, SCENARIOS

    needs: dict[str, int] = {}
    shortfalls: list[str] = []
    problems: list[str] = []
    unsorted = unsorted_files()

    def need(sha: str, rows: int) -> None:
        needs[sha] = max(needs.get(sha, 0), rows)

    def last_position(frame, column: str | None, keys: list[str], what: str) -> int:
        # Descriptor files are keyed on their first column
        column = column or frame.collect_schema().names()[0]
        rows = (frame.with_row_index('_row').filter(pl.col(column).is_in(keys))
                .group_by(column).agg(pl.col('_row').min()).collect())
        absent = set(keys) - set(rows[column].to_list())
        if absent:
            shortfalls.append(f'{what}: {len(absent)} of {len(keys)} ids not in the measured prefix')
        return int(rows['_row'].max()) + 1 if rows.height else 0

    def check_files(version: str, entry: dict) -> set[str]:
        """Report missing columns and broken orders; return the file types not to use."""
        broken = set()
        for ftype in sorted(set(REQUIRED_COLUMNS) | set(SORTED_KEYS)):
            if ftype not in entry:
                continue
            name, sha = entry[ftype]['name'], entry[ftype]['sha256']
            frame = installed_parquet(root, version, name)
            wanted = (*REQUIRED_COLUMNS.get(ftype, ()), *([SORTED_KEYS[ftype]] if ftype in SORTED_KEYS else []))
            lacking = [column for column in wanted if column not in frame.collect_schema().names()]
            if lacking:
                problems.append(f'{version} {ftype} ({name}): no {", ".join(lacking)} column')
                broken.add(ftype)
            elif ftype in SORTED_KEYS and sha not in unsorted:
                where = order_break(frame.select(SORTED_KEYS[ftype]).collect().to_series())
                if where:
                    problems.append(
                        f'{version} {ftype} ({name}, {sha[:8]}): not sorted by {SORTED_KEYS[ftype]} ({where}), '
                        'so its slice may not join the others. If that is expected, give its entry in '
                        'tests/data/slice_bytes.json an "unsorted" reason.')
        return broken

    for version in revisions(links):
        files = links[version]
        entry = {ftype: download._iter_entries(data)[0] for ftype, data in files.items()
                 if not ftype.startswith('__')}
        absent = [ftype for ftype in _MEASURED_FTYPES if ftype not in entry]
        if absent:
            problems.append(f'{version}: no {", ".join(absent)} file in its links')
            continue
        try:
            broken = check_files(version, entry)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                proteins = None if 'proteins' in broken else reader.read_protein_set(version=version,
                                                                                    source_path=root)
                for stereo, plusplus, ftype in ((False, True, 'papyrus++'), (False, False, '2D_papyrus'),
                                                (True, False, '3D_papyrus')):
                    if proteins is None or ftype in broken:
                        continue
                    data = reader.read_papyrus(is3d=stereo, version=version, plusplus=plusplus,
                                               source_path=root).with_row_index('_row')
                    rows = SAMPLE_SIZE
                    for scenario in SCENARIOS.values():
                        if not scenario.applies(stereo, plusplus):
                            continue
                        found = scenario.chain(data, proteins)
                        if isinstance(found, pl.LazyFrame):
                            found = found.collect()
                        positions = found['_row'].sort().to_list()
                        wanted = scenario.min_rows(stereo, plusplus)
                        if not positions:
                            problems.append(f'{version} {ftype} {scenario.name}: no row at all in the measured '
                                            'prefix; a value it filters on may have changed')
                        elif len(positions) < wanted:
                            shortfalls.append(f'{version} {ftype} {scenario.name}: {len(positions)} of {wanted} rows')
                        else:
                            rows = max(rows, positions[wanted - 1] + 1)
                        for kind in scenario.must_include:
                            first = found.filter(kind)['_row'].min()
                            if first is None:
                                shortfalls.append(f'{version} {ftype} {scenario.name}: no row where {kind}')
                            else:
                                rows = max(rows, first + 1)
                    need(entry[ftype]['sha256'], max(rows, MIN_ROWS))
            if 'papyrus++' not in broken:
                sample = (installed_parquet(root, version, entry['papyrus++']['name'])
                          .select('connectivity').head(SAMPLE_SIZE).collect()['connectivity'].unique().to_list())
                for ftype in ('2D_mold2', '2D_cddd', '2D_mordred', '2D_fingerprint', '2D_structures'):
                    if ftype in broken:
                        continue
                    frame = installed_parquet(root, version, entry[ftype]['name'])
                    need(entry[ftype]['sha256'], max(SAMPLE_SIZE, last_position(
                        frame, SORTED_KEYS[ftype], sample, f'{version} {ftype}')))
            for ftype in ('3D_mordred', '3D_fingerprint', '3D_structures', 'proteins_prodec'):
                if ftype in entry:
                    need(entry[ftype]['sha256'], SAMPLE_SIZE)
            if proteins is not None:
                targets = proteins['target_id'].head(PROTEIN_SAMPLE_SIZE).to_list()
                frame = installed_parquet(root, version, entry['proteins_unirep']['name'])
                # Not every target has UniRep descriptors
                need(entry['proteins_unirep']['sha256'], max(SAMPLE_SIZE, last_position(
                    frame, None, targets, f'{version} proteins_unirep')))
        except Exception as exc:  # reported with the other problems
            problems.append(f'{version}: measuring failed with {type(exc).__name__}: {exc}')
    return needs, shortfalls, problems


def measure(work: Path, links: dict | None = None,
            versions: list[str] | None = None) -> tuple[dict[str, int], list[str], list[str]]:
    """Measure the bytes of each file the tests need, with the unmet needs and problems."""
    links = load_links() if links is None else links
    if versions is not None:
        links = {version: links[version] for version in versions}
    files = unique_files(links)
    caps = {sha: min(measure_cap(ftype), entry['size'])
            for sha, (ftype, entry, _) in files.items() if ftype not in WHOLE_FTYPES}
    cache_dir = build_slice_cache(work / 'cache', caps, links, keep_raw=True)
    root = install_slices(work / 'root', cache_dir, sizes=caps, links=links)
    needs, shortfalls, problems = _rows_needed(root, links)
    table: dict[str, int] = {}
    for sha, rows in needs.items():
        ftype, entry, _ = files[sha]
        meta = json.loads((cache_dir / f'{sha}.json').read_text())
        if rows > meta['records']:
            shortfalls.append(f'{entry["name"]} ({sha[:8]}): needs {rows} records, '
                              f'{meta["records"]} in {meta["source_bytes"]} bytes')
            continue
        text, steps, _ = decompress_steps((cache_dir / 'raw' / sha).read_bytes())
        ends = record_ends(text, _is_sd(entry['name']))
        end = ends[rows - 1] if rows <= len(ends) else len(text)  # no final newline
        table[sha] = next(fed for fed, out in steps if out >= end)
    return dict(sorted(table.items(), key=lambda item: files[item[0]][2][0])), shortfalls, problems


def merge_measured(table: dict, measured: dict[str, int], links: dict, partial: bool,
                   unpublished: bool = False) -> dict:
    """Merge *measured* sizes into *table*; with *partial*, larger sizes are kept."""
    files = unique_files(links)
    entries = table.setdefault('files', {})
    today = datetime.date.today().isoformat()
    for sha, nbytes in measured.items():
        ftype, entry, versions = files[sha]
        old = entries.get(sha, {})
        if partial:
            nbytes = max(nbytes, old.get('bytes', 0))
            versions = old.get('versions', []) + [v for v in versions if v not in old.get('versions', [])]
        new = {'bytes': nbytes, 'ftype': ftype, 'name': entry['name'], 'versions': versions, 'measured': today}
        new.update({key: value for key, value in old.items() if key not in new and key != 'unpublished'})
        if unpublished:
            new['unpublished'] = True
        entries[sha] = new
    return table


def _print_table(table: dict[str, int], links: dict) -> None:
    files = unique_files(links)
    for sha, nbytes in table.items():
        ftype, _, versions = files[sha]
        print(f'{sha}  {nbytes:>12_}  {ftype} of {", ".join(versions)}')
    print(f'# {len(table)} files, {sum(table.values()) / 2 ** 20:.1f} MB in all')


def main(argv: list[str] | None = None) -> int:
    """Install the slices (no command), only download them, or measure their sizes."""
    parser = argparse.ArgumentParser(prog='python -m tests.papyrus_slices', description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command')
    commands.add_parser('download', help='only download the slices into PAPYRUS_SLICE_CACHE')
    measuring = commands.add_parser('measure', help='work out how many bytes of each file the tests need')
    measuring.add_argument('workdir', nargs='?', type=Path,
                           help='where to download and install the measured prefixes (default: a temporary '
                                'folder, removed afterwards)')
    measuring.add_argument('--write', action='store_true', help=f'merge the sizes into {SLICE_TABLE_FILE.name}')
    measuring.add_argument('--missing-only', action='store_true',
                           help=f'only the revisions with files {SLICE_TABLE_FILE.name} has no size for')
    measuring.add_argument('--local', type=Path, metavar='FOLDER',
                           help='measure the release whose files are in FOLDER instead of links.json')
    measuring.add_argument('--version', help='with --local: the version the release will be, e.g. 2025.06.1')
    args = parser.parse_args(argv)

    os.environ.setdefault('PAPYRUS_SLICE_ROOT', str(CLI_HOME / 'root'))
    if args.command == 'download':
        print(f'Slices in {build_slice_cache()}')
        return 0
    if args.command != 'measure':
        print(f'Installed in {install_slices()}')
        return 0

    if args.local and args.missing_only:
        parser.error('--local measures one release: --missing-only does not apply')
    if bool(args.local) != bool(args.version):
        parser.error('--local and --version go together')
    links, versions, context = load_links(), None, contextlib.nullcontext()
    if args.local:
        try:
            links, old_fmt = local_release(args.local, args.version)
        except ValueError as exc:
            parser.error(str(exc))
        context = registered_version(args.version, old_fmt)
    elif args.missing_only:
        versions = revisions_missing_sizes(links)
        if not versions:
            print(f'Every sliced file of links.json has a size in {SLICE_TABLE_FILE.name}: nothing to measure.')
            return 0
        print(f'Measuring {", ".join(versions)}', flush=True)
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix='papyrus-measure-'))
    with context:
        try:
            found, shortfalls, problems = measure(workdir, links, versions)
        finally:
            if args.workdir is None:
                shutil.rmtree(workdir, ignore_errors=True)
        measured_links = links if versions is None else {version: links[version] for version in versions}
        _print_table(found, measured_links)
        for shortfall in shortfalls:
            print('SHORT:', shortfall)
        for problem in problems:
            print('PROBLEM:', problem)
        if args.write:
            table = merge_measured(load_slice_table(), found, measured_links,
                                   partial=bool(args.local or args.missing_only), unpublished=bool(args.local))
            write_slice_table(table)
            print(f'Wrote {len(found)} size(s) to {SLICE_TABLE_FILE}'
                  + (': review them, they were measured despite the problems above' if problems else ''))
    if problems:
        print(f'{len(problems)} problem(s): the sizes of those files cannot be trusted until they are fixed.')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
