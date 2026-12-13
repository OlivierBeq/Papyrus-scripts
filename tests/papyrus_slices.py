# -*- coding: utf-8 -*-

"""Small, real Papyrus data for the tests: the first bytes of every file of every revision.

    python -m tests.papyrus_slices           # download and install the slices
    python -m tests.papyrus_slices download  # only download them
    python -m tests.papyrus_slices measure   # work out SLICE_BYTES again

PAPYRUS_SLICE_CACHE and PAPYRUS_SLICE_ROOT set where slices are kept and installed.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import lzma
import os
import shutil
import sys
import time
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import requests

from src.papyrus_scripts import download
from src.papyrus_scripts.utils.IO import new_session

LINKS_FILE = Path(__file__).resolve().parent.parent / 'src' / 'papyrus_scripts' / 'utils' / 'links.json'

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

#: Compressed bytes taken from each sliced file, by sha256.
SLICE_BYTES: dict[str, int] = {
}


def slice_cache() -> Path:
    """Folder of the downloaded slices, kept between runs."""
    default = Path.home() / '.cache' / 'papyrus-test-slices' / 'cache'
    return Path(os.environ.get('PAPYRUS_SLICE_CACHE') or default)


def slice_root() -> Path:
    """Papyrus data root the slices are installed into."""
    default = Path.home() / '.cache' / 'papyrus-test-slices' / 'root'
    return Path(os.environ.get('PAPYRUS_SLICE_ROOT') or default)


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


def _is_sd(name: str) -> bool:
    return name.lower().endswith('.sd.xz')


def fetch(session: requests.Session, url: str, nbytes: int | None = None, attempts: int = 4) -> bytes:
    """Return the first *nbytes* of *url*, or all of it."""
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
                       f'{files[missing[0]][1]["name"]}: run `python -m tests.papyrus_slices measure`.')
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


#: Bytes measured from per file type
_MEASURE_CAPS = {**{ftype: MAX_BYTES for ftype in BIOACTIVITY_FTYPES}, '3D_papyrus': 60 * 2 ** 20,
                 'proteins_unirep': 12 * 2 ** 20, 'proteins_prodec': 12 * 2 ** 20}
_MEASURE_DEFAULT_CAP = 3 * 2 ** 20


def _installed_parquet(root: Path, version: str, name: str):
    import polars as pl
    found = list((root / 'papyrus' / version).rglob(name.replace('.xz', '.parquet')))
    if len(found) != 1:
        raise FileNotFoundError(f'{name} of {version} is not installed under {root}')
    return pl.scan_parquet(found[0])


def _rows_needed(root: Path, links: dict) -> tuple[dict[str, int], list[str]]:
    """Records each sliced file needs (by sha256), and the unmet needs."""
    import polars as pl

    from src.papyrus_scripts import reader
    from tests.papyrus_scenarios import MIN_ROWS, SCENARIOS

    needs: dict[str, int] = {}
    shortfalls: list[str] = []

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

    for version in revisions(links):
        files = links[version]
        entry = {ftype: download._iter_entries(data)[0] for ftype, data in files.items()
                 if not ftype.startswith('__')}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            proteins = reader.read_protein_set(version=version, source_path=root)
            for stereo, plusplus, ftype in ((False, True, 'papyrus++'), (False, False, '2D_papyrus'),
                                            (True, False, '3D_papyrus')):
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
                    if len(positions) < wanted:
                        shortfalls.append(f'{version} {ftype} {scenario.name}: {len(positions)} of {wanted} rows')
                    elif positions:
                        rows = max(rows, positions[wanted - 1] + 1)
                    for kind in scenario.must_include:
                        first = found.filter(kind)['_row'].min()
                        if first is None:
                            shortfalls.append(f'{version} {ftype} {scenario.name}: no row where {kind}')
                        else:
                            rows = max(rows, first + 1)
                need(entry[ftype]['sha256'], max(rows, MIN_ROWS))
        sample = (_installed_parquet(root, version, entry['papyrus++']['name'])
                  .select('connectivity').head(SAMPLE_SIZE).collect()['connectivity'].unique().to_list())
        for ftype in ('2D_mold2', '2D_cddd', '2D_mordred', '2D_fingerprint', '2D_structures'):
            frame = _installed_parquet(root, version, entry[ftype]['name'])
            need(entry[ftype]['sha256'], max(SAMPLE_SIZE, last_position(
                frame, 'connectivity' if ftype == '2D_structures' else None, sample, f'{version} {ftype}')))
        for ftype in ('3D_mordred', '3D_fingerprint', '3D_structures', 'proteins_prodec'):
            if ftype in entry:
                need(entry[ftype]['sha256'], SAMPLE_SIZE)
        targets = proteins['target_id'].head(PROTEIN_SAMPLE_SIZE).to_list()
        frame = _installed_parquet(root, version, entry['proteins_unirep']['name'])
        # Not every target has UniRep descriptors
        need(entry['proteins_unirep']['sha256'], max(SAMPLE_SIZE, last_position(
            frame, None, targets, f'{version} proteins_unirep')))
    return needs, shortfalls


def measure(work: Path) -> tuple[dict[str, int], list[str]]:
    """Measure the bytes of each file the tests need, with the unmet needs."""
    links = load_links()
    files = unique_files(links)
    caps = {sha: min(_MEASURE_CAPS.get(ftype, _MEASURE_DEFAULT_CAP), entry['size'])
            for sha, (ftype, entry, _) in files.items() if ftype not in WHOLE_FTYPES}
    cache_dir = build_slice_cache(work / 'cache', caps, links, keep_raw=True)
    root = install_slices(work / 'root', cache_dir, sizes=caps, links=links)
    needs, shortfalls = _rows_needed(root, links)
    table: dict[str, int] = {}
    for sha, rows in needs.items():
        ftype, entry, _ = files[sha]
        meta = json.loads((cache_dir / f'{sha}.json').read_text())
        if rows > meta['records']:
            shortfalls.append(f'{entry["name"]} ({sha[:8]}): needs {rows} records, '
                              f'{meta["records"]} in {meta["source_bytes"]} bytes')
            continue
        text, steps, _ = decompress_steps((cache_dir / 'raw' / sha).read_bytes())
        end = record_ends(text, _is_sd(entry['name']))[rows - 1]
        table[sha] = next(fed for fed, out in steps if out >= end)
    return dict(sorted(table.items(), key=lambda item: files[item[0]][2][0])), shortfalls


def _print_table(table: dict[str, int], links: dict) -> None:
    files = unique_files(links)
    print('SLICE_BYTES: dict[str, int] = {')
    for sha, nbytes in table.items():
        ftype, entry, versions = files[sha]
        print(f"    '{sha}': {nbytes:_},  # {ftype} of {', '.join(versions)}")
    print('}')
    print(f'# {len(table)} files, {sum(table.values()) / 2 ** 20:.1f} MB in all')


if __name__ == '__main__':
    if sys.argv[1:2] == ['download']:
        print(f'Slices in {build_slice_cache()}')
    elif sys.argv[1:2] == ['measure']:
        work = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / '.cache' / 'papyrus-test-slices' / 'measure'
        found, problems = measure(work)
        _print_table(found, load_links())
        for problem in problems:
            print('SHORT:', problem)
    else:
        print(f'Installed in {install_slices()}')
