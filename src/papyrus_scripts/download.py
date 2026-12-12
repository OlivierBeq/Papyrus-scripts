# -*- coding: utf-8 -*-

"""Download utilities of the Papyrus scripts."""

import multiprocessing as mp
import os
import queue
import shutil
import textwrap
import unicodedata
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pystow
import requests
from tqdm.auto import tqdm

from .utils.IO import (
    PBAR_NCOLS,
    PapyrusVersion,
    _set_root_folder,
    assert_sha256sum,
    convert_sd_to_parquet,
    convert_xz_to_parquet,
    data_type_section_default,
    data_type_section_dictionary,
    enough_disk_space,
    get_disk_space,
    get_papyrus_links,
    load_data_type_schemas,
    new_session,
    notebook_safe_ncols,
    read_jsonfile,
    widen_indeterminate_notebook_bar,
    write_jsonfile,
)

# Download / integrity constants
_CHUNKSIZE = 1_048_576  # 1 MB per streaming chunk
_RETRIES = 3

#: (connect, read) timeouts in seconds
_TIMEOUT = (10, 30)

#: Map of identifiers in .data_types.json
_SCHEMA_KEY_BY_FTYPE = {
    'papyrus++':       'papyrus',
    '2D_papyrus':      'papyrus',
    '3D_papyrus':      'papyrus',
    '2D_mold2':        'mold2',
    '2D_cddd':         'CDDD',
    '2D_mordred':      'mordred_2D',
    '3D_mordred':      'mordred_3D',
    '2D_fingerprint':  'ECFP6',
    '3D_fingerprint':  'E3FP',
    'proteins':        'proteins',
    'proteins_unirep': 'unirep',
    'proteins_prodec': 'prodec',
}

#: File types whose empty strings are not nulls
_NULL_VALUES_BY_FTYPE: dict[str, list] = {'proteins': []}

#: Extra columns to dictionary-encode per file type
_EXTRA_DICTIONARY_BY_FTYPE: dict[str, list[str]] = {
    ftype: ['CID', 'SMILES', 'connectivity', 'InChIKey', 'InChI', 'InChI_AuxInfo']
    for ftype in ('2D_papyrus', '3D_papyrus')
}


def _dictionary_columns(ftype: str, schema_key: str | None) -> list[str] | None:
    """Return the columns to dictionary-encode for *ftype*, or None."""
    shared = data_type_section_dictionary(schema_key) if schema_key else None
    extra = _EXTRA_DICTIONARY_BY_FTYPE.get(ftype)
    if not shared:
        return list(extra) if extra else None
    return shared + [c for c in extra if c not in shared] if extra else shared

#: Map of row-count keys in data_size.json
_SIZE_KEY_BY_FTYPE = {
    'papyrus++':       'papyrus_++',
    '2D_papyrus':      'papyrus_2D',
    '3D_papyrus':      'papyrus_3D',
    'proteins':        'papyrus_proteins',
    '2D_mold2':        'mold2',
    '2D_cddd':         'CDDD',
    '2D_mordred':      'mordred_2D',
    '3D_mordred':      'mordred_3D',
    '2D_fingerprint':  'ECFP6',
    '3D_fingerprint':  'E3FP',
    'proteins_unirep': 'unirep',
    'proteins_prodec': 'prodec',
    '2D_structures':   'structures_2D',
    '3D_structures':   'structures_3D',
}

#: Row counts missing from data_size.json, by sha256
_ROW_COUNT_OVERRIDE_BY_SHA256: dict[str, int] = {
    '3211a62f18ccb7ccc13f885374c1462efeb83ab0e98ed62d2645723f7dc9f1a1': 7505,
}


def _size_for_ftype(sizes: dict, ftype: str, sha256: str | None = None) -> int | None:
    """Return *ftype*'s row count from data_size.json, or None."""
    key = _SIZE_KEY_BY_FTYPE.get(ftype)
    if key in sizes:
        return sizes[key]
    if ftype == 'papyrus++' and 'papyrus++' in sizes:  # key used up to 2022.11.4
        return sizes['papyrus++']
    if sha256 is not None and sha256 in _ROW_COUNT_OVERRIDE_BY_SHA256:
        return _ROW_COUNT_OVERRIDE_BY_SHA256[sha256]
    return None


#: Width of printed banners
_BANNER_WIDTH = 78


def _display_width(text: str) -> int:
    """Approximate the terminal width of *text*."""
    return sum(2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1 for ch in text)


def _ljust_display(text: str, width: int) -> str:
    """Right-pad *text* with spaces until it occupies *width* display columns."""
    return text + ' ' * max(0, width - _display_width(text))


def _print_banner(emoji: str, title: str, *lines: str) -> None:
    """Print a boxed, emoji-tagged banner for a user-facing notice/error."""
    inner_width = _BANNER_WIDTH - 2
    text_width = _BANNER_WIDTH - 3  # inner_width, minus the leading space after '│'
    rule = '─' * inner_width

    def _row(text: str) -> str:
        return f'│ {_ljust_display(text, text_width)}│'

    print(f'┌{rule}┐')
    print(_row(f'{emoji} {title}'))
    if lines:
        print(f'├{rule}┤')
        for line in lines:
            for wrapped in textwrap.wrap(line, text_width) or ['']:
                print(_row(wrapped))
    print(f'└{rule}┘')


def _requirements_already_extracted(papyrus_version_root) -> bool:
    """Whether the 'requirements' zip was already downloaded and extracted (it's deleted after extraction)."""
    return (
        papyrus_version_root.join(name='data_types.json').is_file()
        and papyrus_version_root.join(name='data_size.json').is_file()
    )


def _parquet_sibling(fpath: Path) -> Path | None:
    """Return the .parquet sibling of an .xz file, or None if not convertible."""
    name = fpath.name.lower()
    if name.endswith('.tsv.xz') or name.endswith('.sd.xz'):
        return fpath.with_suffix('.parquet')
    return None


def _resolve_versions(
    version: str | list[str],
    files: dict,
    all_revisions: bool = False,
) -> list[PapyrusVersion]:
    """Normalise *version* into a sorted, deduplicated list of PapyrusVersion objects.

    :param version: raw version argument passed by the caller
    :param files: links dictionary returned by get_papyrus_links
    :param all_revisions: expand to every revision, not just the latest
    :raises ValueError: if an unrecognised version string is supplied
    """
    _aliases = PapyrusVersion.aliases

    # Derive the latest version from the local aliases table - no network call.
    _latest_alias = _aliases['alias'].max()
    _latest_rev = _aliases[_aliases['alias'] == _latest_alias]['revision'].max()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        latest_pv = PapyrusVersion(version=f'{_latest_alias}.{_latest_rev}')

    # Canonical keys only (skip legacy '05.X'-style keys for user-facing messages).
    canonical_keys = [k for k in files if k.count('.') == 2]

    if not isinstance(version, list):
        version = [version]

    resolved: list[PapyrusVersion] = []
    for v in version:
        if v == 'latest':
            resolved.append(latest_pv)

        elif v == 'all':
            if all_revisions:
                # Every canonical key in links.json that aliases.json can resolve.
                for key in canonical_keys:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            resolved.append(PapyrusVersion(version=key))
                    except ValueError:
                        warnings.warn(
                            f'{key!r} is in links.json but has no entry in aliases.json; skipping.',
                            UserWarning,
                            stacklevel=3,
                        )
            else:
                # Default: latest revision of each known alias only.
                latest_rows = (
                    _aliases
                    .assign(_r=_aliases['revision'].astype(int))
                    .sort_values('_r')
                    .groupby('alias', sort=False)
                    .last()
                    .reset_index()
                )
                for _, row in latest_rows.iterrows():
                    canonical = f"{row['alias']}.{row['revision']}"
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        pv = PapyrusVersion(version=canonical)
                    if pv.version in files or pv.version_old_fmt in files:
                        resolved.append(pv)

        elif all_revisions and v.count('.') < 2:
            # Two-part alias or old-format string: expand all known revisions.
            # Resolve the two-part string to its canonical alias (e.g. '2022.04').
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    _probe = PapyrusVersion(version=v)
                alias = _probe._version
            except ValueError:
                alias = v  # try as-is; will fail at the key-check below if invalid
            # Use links.json as the authoritative list of available revisions for
            # this alias (aliases.json only carries the latest revision per alias).
            prefix = alias + '.'
            matching_keys = sorted(
                [k for k in canonical_keys if k.startswith(prefix)],
                key=lambda k: int(k.split('.')[-1]),
            )
            if not matching_keys:
                valid = ['latest', 'all'] + canonical_keys
                raise ValueError(
                    f'version must be one of [{", ".join(valid)}], got {v!r}',
                )
            for key in matching_keys:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    pv = PapyrusVersion(version=key)
                resolved.append(pv)

        else:
            try:
                pv = PapyrusVersion(version=v)
            except ValueError:
                valid = ['latest', 'all'] + canonical_keys
                raise ValueError(
                    f'version must be one of [{", ".join(valid)}], got {v!r}',
                ) from None
            if pv.version not in files and pv.version_old_fmt not in files:
                valid = ['latest', 'all'] + canonical_keys
                raise ValueError(
                    f'version must be one of [{", ".join(valid)}], got {v!r}',
                )
            resolved.append(pv)

    # Deduplicate while preserving sort order (oldest first).
    seen: set = set()
    unique: list[PapyrusVersion] = []
    for pv in sorted(set(resolved)):
        if pv not in seen:
            seen.add(pv)
            unique.append(pv)
    return unique


def _file_path(papyrus_version_root: pystow.Module, ftype: str, fname: str) -> Path:
    """Return the absolute path where *fname* of type *ftype* should be stored.

    The mapping follows the original layout:
    * bioactivity/protein/metadata files  -> version root
    * structure files                     -> ``structures/`` sub-folder
    * everything else (descriptors ...)    -> ``descriptors/`` sub-folder

    :param papyrus_version_root: pystow module for the specific version
    :param ftype: logical file-type key (e.g. ``'2D_papyrus'``, ``'2D_mold2'``)
    :param fname: bare filename
    """
    _ROOT_FTYPES = {
        'papyrus++', '2D_papyrus', '3D_papyrus',
        'proteins', 'data_types', 'data_size',
        'readme', 'license', 'requirements',
    }
    _STRUCTURE_FTYPES = {'2D_structures', '3D_structures'}

    if ftype in _ROOT_FTYPES:
        return papyrus_version_root.join(name=fname)
    if ftype in _STRUCTURE_FTYPES:
        return papyrus_version_root.join('structures', name=fname)
    return papyrus_version_root.join('descriptors', name=fname)


def _iter_entries(ftype_data) -> list[dict]:
    """Return *ftype_data* as a list of file-entry dicts.

    Normalises the raw links-JSON value, which may be a single dict or a
    list of dicts, to always a list.

    :param ftype_data: value from the links JSON for a given file type
    :raises ValueError: if the value is neither a dict nor a list
    """
    if isinstance(ftype_data, dict):
        return [ftype_data]
    if isinstance(ftype_data, list):
        return ftype_data
    raise ValueError(
        f'Papyrus links file corrupted: expected dict or list, '
        f'got {type(ftype_data).__name__!r}.',
    )


def _total_size(ftypes: set, version_files: dict) -> int:
    """Sum the byte sizes of all entries in *ftypes* for a single version.

    :param ftypes: set of logical file-type keys to include
    :param version_files: the sub-dict from the links JSON for that version
    """
    total = 0
    for ftype in ftypes:
        for entry in _iter_entries(version_files[ftype]):
            total += entry['size']
    return total


def _update_versions_json(
        papyrus_root: pystow.Module,
        pv: PapyrusVersion,
        add: bool,
) -> None:
    """Add or remove *pv* from the local ``versions.json`` registry.

    :param papyrus_root: pystow module for the top-level Papyrus folder
    :param pv: the version to register or deregister
    :param add: True to add the version, False to remove it
    """
    json_file = papyrus_root.join(name='versions.json')
    # versions.json is always written as a JSON array (see the write_jsonfile call below).
    existing = cast(list, read_jsonfile(json_file)) if json_file.is_file() else []
    path_key = pv.pystow_path_key
    if add:
        updated = sorted(set(existing + [path_key]))
    else:
        updated = sorted(v for v in existing if v != path_key)
    write_jsonfile(updated, json_file)


def _get_version_files(files: dict, pv: PapyrusVersion) -> dict:
    """Return the file-metadata sub-dict for *pv* from the links dictionary.

    Tries the canonical key (``pv.version``, e.g. ``'2022.04.2'``) first,
    then falls back to the old-format key (``pv.version_old_fmt``, e.g.
    ``'05.4'``) for transitional ``links.json`` files that still carry both
    key styles.  Emits a :class:`DeprecationWarning` when the old-format key
    is used or when the entry itself carries a ``'__deprecated__'`` field.

    :param files: full links dict from :func:`~papyrus_scripts.utils.IO.get_papyrus_links`
    :param pv: version whose file metadata to retrieve
    :raises KeyError: if neither the canonical nor the old-format key is found
    """
    if pv.version in files:
        entry = files[pv.version]
    elif pv.version_old_fmt in files:
        warnings.warn(
            f"links.json uses the legacy key {pv.version_old_fmt!r}. "
            f"Upgrade papyrus-scripts to use the new key {pv.version!r}.",
            DeprecationWarning,
            stacklevel=3,
        )
        entry = files[pv.version_old_fmt]
    else:
        raise KeyError(
            f"No download links found for version {pv.version!r} "
            f"(also tried legacy key {pv.version_old_fmt!r}).",
        )
    msg = entry.get('__deprecated__')
    if msg:
        warnings.warn(msg, DeprecationWarning, stacklevel=3)
    return entry


#: End-of-queue sentinel
_CONVERSION_DONE = None


#: Messages put on the progress queue by _convert_worker, consumed by
#: _drain_progress_queue in the parent process:
#: ('start', desc, total_rows) - new file: reset row count, set desc/total
#: ('reset',)   - dtype drift healing: undo credited rows, reset row count
#: ('chunk', n) - n more rows written; advances the row-unit progress bar
#: ('done',)    - current file finished
_PROGRESS_START = 'start'
_PROGRESS_RESET = 'reset'
_PROGRESS_CHUNK = 'chunk'
_PROGRESS_DONE = 'done'


def _run_conversion_task(
        task: dict,
        on_progress: Callable[[int], None] | None = None,
        on_reset: Callable[[], None] | None = None,
) -> None:
    """Convert one file to Parquet, then delete the original."""
    fpath: Path = task['fpath']
    parquet_path: Path = task['parquet_path']
    if fpath.name.lower().endswith('.sd.xz'):
        convert_sd_to_parquet(fpath, parquet_path, on_progress=on_progress)
    else:
        convert_xz_to_parquet(
            fpath, parquet_path,
            separator='\t',
            schema_overrides=task['schema_overrides'],
            default_dtype=task['default_dtype'],
            null_values=task['null_values'],
            dictionary_columns=task['dictionary_columns'],
            on_progress=on_progress,
            on_reset=on_reset,
        )
    fpath.unlink()


def usable_cpu_count() -> int:
    """Return the number of CPUs this process may use."""
    try:
        return len(os.sched_getaffinity(0))  # Linux only
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _start_converter(
        progress: bool,
        # Quoted: mp.Queue is a function
) -> 'tuple[mp.Process | None, mp.Queue | None, mp.Queue | None, queue.Queue | mp.Queue]':
    """Start the conversion process; the first three values are None to convert inline."""
    if usable_cpu_count() > 1:
        try:
            task_queue: mp.Queue = mp.Queue(maxsize=1)
            error_queue: mp.Queue = mp.Queue()
            progress_queue: mp.Queue = mp.Queue()
            process = mp.Process(
                target=_convert_worker,
                args=(task_queue, error_queue, progress_queue, progress),
                daemon=True,
            )
            process.start()
        except (OSError, ValueError, ImportError, RuntimeError):
            pass  # convert inline rather than fail
        else:
            return process, task_queue, error_queue, progress_queue
    return None, None, None, queue.Queue()


def _convert_worker(
        task_queue: mp.Queue,
        error_queue: mp.Queue,
        progress_queue: mp.Queue,
        progress: bool,
) -> None:
    """Convert queued files in a separate process until the sentinel is read.

    :param task_queue: FIFO of conversion tasks, fed by the parent process
    :param error_queue: receives None, or the error message
    :param progress_queue: conversion-progress messages
    :param progress: whether to report progress
    """
    try:
        while True:
            task = task_queue.get()
            if task is _CONVERSION_DONE:
                error_queue.put(None)
                return
            if progress:
                progress_queue.put((_PROGRESS_START, task['desc'], task['total_rows']))
            try:
                _run_conversion_task(
                    task,
                    on_progress=(
                        (lambda n: progress_queue.put((_PROGRESS_CHUNK, n)))
                        if progress else None
                    ),
                    on_reset=(
                        (lambda: progress_queue.put((_PROGRESS_RESET,)))
                        if progress else None
                    ),
                )
            except BaseException as exc:
                error_queue.put(f'{type(exc).__name__}: {exc}')
                return
            if progress:
                progress_queue.put((_PROGRESS_DONE,))
    except BaseException:
        # Always report, or the parent blocks on error_queue.get()
        error_queue.put('worker exited unexpectedly')
        raise


def download_papyrus(outdir: str | Path | None = None,
                     version: str | list[str] = 'latest',
                     nostereo: bool = True,
                     stereo: bool = False,
                     only_pp: bool = True,
                     structures: bool = False,
                     descriptors: str | list[str] | None = 'all',
                     progress: bool = True,
                     disk_margin: float = 0.10,
                     update_links: bool = True,
                     all_revisions: bool = False,
                     keep_xz: bool = False) -> None:
    """Download the Papyrus data.

    :param outdir: directory where Papyrus data is stored (default: pystow's directory)
    :param version: version of the dataset to be downloaded
    :param nostereo: should 2D data be downloaded
    :param only_pp: download only the curated Papyrus++ subset
    :param stereo: should 3D data be downloaded
    :param structures: should molecule structures be downloaded
    :param descriptors: should molecular and protein descriptors be downloaded
    :param progress: should progress be displayed
    :param disk_margin: percent of free disk space to keep
    :param update_links: Should links be updated (allows new versions to be fetched)
    :param all_revisions: when False (default), ``'all'`` and two-part alias strings
        expand to only the latest revision of each version; when True, all revisions
        present in the links file are included
    :param keep_xz: by default (False), every downloaded tabular ``.tsv.xz``
        file (bioactivities, protein targets, descriptors) is losslessly
        converted to ``.parquet`` and the ``.xz`` original is deleted, so
        ``papyrus_scripts.reader`` can lazily scan Parquet instead of
        decompressing LZMA on every read. Set to True to keep the ``.xz``
        files as-is (e.g. if you intend to transcode them with
        :func:`~papyrus_scripts.utils.IO.convert_xz_to_gz` /
        :func:`~papyrus_scripts.utils.IO.convert_gz_to_xz`, which require
        the compressed originals to be present).
    """
    _set_root_folder(outdir)

    # Warn if any data downloaded with the old versioning format exists on disk.
    _versions_json = pystow.join('papyrus', name='versions.json')
    if _versions_json.is_file():
        _old_fmt_keys = set(PapyrusVersion.aliases['version'].values)
        _stale = [v for v in (read_jsonfile(_versions_json) or []) if v in _old_fmt_keys]
        if _stale:
            version_flags = ' '.join(f'--version {v}' for v in _stale)
            _print_banner(
                '📢', 'Notice: new data folder layout',
                'Papyrus-scripts now uses a new folder layout that includes the',
                'revision number (e.g. 2022.04.2/ instead of 05.4/).',
                'Existing data downloaded with the previous format was found:',
                f'  {", ".join(_stale)}',
                'Please remove those old folders before downloading new data:',
                f'  papyrus clean {version_flags} --remove_version',
                f'(or remove_papyrus(version={_stale!r}, version_root=True) from Python)',
            )

    files = get_papyrus_links(offline=not update_links)
    versions = _resolve_versions(version, files, all_revisions=all_revisions)

    if descriptors is None:
        descriptors = []
    if not isinstance(descriptors, list):
        descriptors = [descriptors]

    papyrus_root = pystow.module('papyrus')
    session = new_session()

    for pv in versions:
        version_files = _get_version_files(files, pv)
        papyrus_version_root = pystow.module('papyrus', pv.pystow_path_key)

        # Build the set of logical file-type keys to download
        downloads: set = {'readme', 'requirements', 'proteins'}

        if nostereo:
            downloads.add('papyrus++')
            if not only_pp:
                downloads.add('2D_papyrus')
            elif progress:
                _print_banner(
                    '💡', 'Downloading the Papyrus++ subset',
                    'You are downloading the high-quality Papyrus++ dataset.',
                    'Should you want to access the entire, though of lower quality,',
                    'Papyrus dataset, look into additional switches of this command.',
                )
            if structures:
                downloads.add('2D_structures')
            if 'mold2' in descriptors or 'all' in descriptors:
                downloads.add('2D_mold2')
            if 'cddd' in descriptors or 'all' in descriptors:
                downloads.add('2D_cddd')
            if 'mordred' in descriptors or 'all' in descriptors:
                downloads.add('2D_mordred')
            if 'fingerprint' in descriptors or 'all' in descriptors:
                downloads.add('2D_fingerprint')

        if stereo:
            downloads.add('3D_papyrus')
            if structures:
                downloads.add('3D_structures')
            if 'mordred' in descriptors or 'all' in descriptors:
                downloads.add('3D_mordred')
            if 'fingerprint' in descriptors or 'all' in descriptors:
                downloads.add('3D_fingerprint')

        if 'unirep' in descriptors or 'all' in descriptors:
            downloads.add('proteins_unirep')
        if 'prodec' in descriptors or 'all' in descriptors:
            # prodec was added in a later version; skip silently for 'all'
            if 'proteins_prodec' in version_files:
                downloads.add('proteins_prodec')
            elif 'prodec' in descriptors:
                warnings.warn(
                    f'ProDEC descriptors are not available for Papyrus version {pv}. Skipping.',
                    stacklevel=2,
                )

        # Drop any key that is absent from this version's link table
        downloads = {ft for ft in downloads if ft in version_files}

        # Drop 'requirements' before the count/total below if already extracted.
        if 'requirements' in downloads and _requirements_already_extracted(papyrus_version_root):
            downloads.discard('requirements')

        # Check available disk space
        total = _total_size(downloads, version_files)

        if progress:
            print(f'📦 {len(downloads)} file(s) to download - {tqdm.format_sizeof(total)}B total')

        base = papyrus_version_root.base
        free = get_disk_space(base)
        remaining = free - total
        if remaining <= 0:
            _print_banner(
                '🚫', 'Not enough disk space',
                'There would be no space left on disk after this download.',
                f'Available: {tqdm.format_sizeof(free)}B',
                f'Required:  {tqdm.format_sizeof(total)}B',
            )
            return
        if not enough_disk_space(base, total, disk_margin):
            _print_banner(
                '⚠️', 'Low disk space after download',
                f'Only {disk_margin:.0%} of free space is normally kept as a safety margin.',
                f'Available: {tqdm.format_sizeof(free)}B',
                f'Required:  {tqdm.format_sizeof(total)}B',
                f'Remaining after download: {tqdm.format_sizeof(remaining)}B',
            )
            confirmation = input('Continue with the download anyway (Y/N): ')
            if confirmation != 'Y':
                print('Download was aborted.')
                return

        # 'requirements' goes first: it carries the schema the others need.
        ordered_ftypes = sorted(downloads, key=lambda ft: ft not in ('readme', 'requirements'))

        if progress:
            pbar = tqdm(
                total=total,
                desc=f'Downloading version {pv.version}',
                unit='B',
                unit_scale=True,
                ncols=notebook_safe_ncols(PBAR_NCOLS),
                position=0,
            )

        schemas: dict = {}
        sizes: dict = {}
        metadata_loaded = False

        # Conversion runs in a separate process, or inline
        # noqa: B023 below: closures are only called within this iteration
        converter_process: mp.Process | None = None
        task_queue: mp.Queue | None = None
        error_queue: mp.Queue | None = None
        progress_queue: queue.Queue | mp.Queue | None = None
        converting_pbar: tqdm | None = None
        current_desc = ''
        current_rows = 0
        current_total: int | None = None

        def _update_current_file_description() -> None:
            # Only ever called once converting_pbar has been created (see call sites).
            if converting_pbar is None:  # noqa: B023
                raise RuntimeError('converting_pbar not created despite progress=True')
            total_str = f'{current_total:,}' if current_total is not None else '?'  # noqa: B023
            converting_pbar.set_description(f'{current_desc} ({current_rows:,}/{total_str} rows)')  # noqa: B023

        def _mark_current_file_complete() -> None:
            # Only ever called once converting_pbar has been created (see call sites).
            if converting_pbar is None:  # noqa: B023
                raise RuntimeError('converting_pbar not created despite progress=True')
            # refresh=False: caller's own refresh() follows right after; two
            # back-to-back refreshes can leave the cursor off by a line on Windows.
            converting_pbar.set_description(f'{current_desc} (complete)', refresh=False)  # noqa: B023

        def _drain_progress_queue() -> None:
            """Apply every conversion-progress message available right now, without blocking."""
            nonlocal current_desc, current_rows, current_total
            # Only ever called once progress_queue has been created (see call sites).
            if progress_queue is None:  # noqa: B023
                raise RuntimeError('progress_queue not created despite progress=True')
            while True:
                try:
                    message = progress_queue.get_nowait()  # noqa: B023
                except queue.Empty:
                    return
                kind = message[0]
                if kind == _PROGRESS_START:
                    _, current_desc, current_total = message
                    current_rows = 0
                elif kind == _PROGRESS_RESET:
                    # Undo rows already credited before restarting from 0.
                    if converting_pbar is not None and current_rows:  # noqa: B023
                        converting_pbar.update(-current_rows)  # noqa: B023
                    current_rows = 0
                elif kind == _PROGRESS_CHUNK:
                    current_rows += message[1]
                # Defensive: messages are only queued when progress is True
                if converting_pbar is None:  # pragma: no cover  # noqa: B023
                    continue
                if kind == _PROGRESS_CHUNK:
                    # update()'s refresh also repaints the description set below.
                    converting_pbar.update(message[1])  # noqa: B023
                    _update_current_file_description()
                elif kind == _PROGRESS_DONE:
                    _mark_current_file_complete()
                    converting_pbar.refresh()  # noqa: B023
                elif kind in (_PROGRESS_START, _PROGRESS_RESET):
                    _update_current_file_description()

        def _wait_for_converter() -> None:
            """Block until the converter process exits, draining progress messages meanwhile.

            Does not close converting_pbar - callers do that via
            _close_converting_pbar, once success/failure is known.
            """
            # Only ever called once converter_process has been started (see call sites).
            if converter_process is None:  # noqa: B023
                raise RuntimeError('converter_process not started')
            while converter_process.is_alive():  # noqa: B023
                _drain_progress_queue()
                converter_process.join(timeout=0.1)  # noqa: B023
            _drain_progress_queue()

        def _close_converting_pbar(success: bool) -> None:
            """Close converting_pbar, topping it up to 100% first on success.

            total is a naive line count that can exceed the true row count
            (see convert_xz_to_parquet's docstring), so n often lands just
            under total even on success - tqdm.notebook then marks the bar
            'danger' (red) as if it had failed. Topping up avoids that;
            skipped on failure, where n < total is a real signal.
            """
            if converting_pbar is None:  # noqa: B023
                return
            if (
                success  # noqa: B023
                and isinstance(converting_pbar.total, (int, float))  # noqa: B023
                and isinstance(converting_pbar.n, (int, float))  # noqa: B023
            ):
                shortfall = converting_pbar.total - converting_pbar.n  # noqa: B023
                if shortfall > 0:
                    converting_pbar.update(shortfall)  # noqa: B023
            converting_pbar.close()  # noqa: B023

        def _convert_inline(task) -> None:
            """Convert one file in this process."""
            if task is _CONVERSION_DONE:
                return
            if progress_queue is None:  # noqa: B023
                raise RuntimeError('progress_queue not created')

            def _report(message) -> None:
                # Nothing else drains the queue meanwhile
                progress_queue.put(message)  # noqa: B023
                _drain_progress_queue()  # noqa: B023

            if progress:  # noqa: B023
                _report((_PROGRESS_START, task['desc'], task['total_rows']))
            try:
                _run_conversion_task(
                    task,
                    on_progress=(lambda n: _report((_PROGRESS_CHUNK, n))) if progress else None,  # noqa: B023
                    on_reset=(lambda: _report((_PROGRESS_RESET,))) if progress else None,  # noqa: B023
                )
            except Exception as exc:
                # Same message as the converter process
                raise RuntimeError(
                    f'Parquet conversion failed: {type(exc).__name__}: {exc}',
                ) from exc
            if progress:  # noqa: B023
                _report((_PROGRESS_DONE,))

        def _enqueue(item) -> None:
            """Put *item* on task_queue, staying responsive while backpressured.

            task_queue's maxsize=1 means this blocks whenever the converter
            hasn't yet taken the previous task - which can be a long wait
            for a large file. A plain blocking put() here previously gave
            zero feedback during that wait, indistinguishable from a
            genuine hang. Retrying with a short timeout instead lets each
            iteration drain the progress queue, which keeps converting_pbar
            live throughout the wait.

            A dead converter never drains task_queue again, so liveness is
            checked on every timeout instead of retrying forever.

            Converts inline without a converter process.
            """
            if converter_process is None:  # noqa: B023
                _convert_inline(item)  # noqa: B023
                return
            if task_queue is None:  # noqa: B023
                raise RuntimeError('task_queue not created')
            while True:
                try:
                    task_queue.put(item, timeout=0.2)  # noqa: B023
                    return
                except queue.Full:
                    if converter_process is not None and not converter_process.is_alive():  # noqa: B023
                        if error_queue is None:  # noqa: B023
                            raise RuntimeError('error_queue not created') from None
                        try:
                            error = error_queue.get(timeout=1.0)  # noqa: B023
                        except queue.Empty:
                            error = 'worker exited unexpectedly'
                        raise RuntimeError(f'Parquet conversion failed: {error}') from None
                    _drain_progress_queue()

        if not keep_xz:
            # (ftype, sha256) per file still needing conversion, for
            # converting_pbar's total - sha256 lets _size_for_ftype fall
            # back to _ROW_COUNT_OVERRIDE_BY_SHA256 if needed.
            to_convert_ftypes: list[tuple[str, str]] = []
            for ftype in ordered_ftypes:
                for entry in _iter_entries(version_files[ftype]):
                    fpath = _file_path(papyrus_version_root, ftype, entry['name'])
                    parquet_path = _parquet_sibling(fpath)
                    if parquet_path is not None and not parquet_path.is_file():
                        to_convert_ftypes.append((ftype, entry['sha256']))

            if progress:
                converting_pbar = tqdm(
                    # Unknown total until sizes is loaded, unless nothing to convert.
                    total=(0 if not to_convert_ftypes else None),
                    desc='Converting files', unit=' row', unit_scale=True,
                    ncols=notebook_safe_ncols(PBAR_NCOLS), position=1,
                )
                widen_indeterminate_notebook_bar(converting_pbar)
            converter_process, task_queue, error_queue, progress_queue = _start_converter(progress)

        try:
            for ftype in ordered_ftypes:
                for entry in _iter_entries(version_files[ftype]):
                    dname = entry['name']
                    durl = entry['url']
                    dsize = entry['size']
                    dhash = entry['sha256']
                    fpath = _file_path(papyrus_version_root, ftype, dname)

                    # Skip if already converted to Parquet, unless the .xz is wanted too.
                    parquet_path = _parquet_sibling(fpath)
                    if not keep_xz and parquet_path is not None and parquet_path.is_file():
                        if progress:
                            pbar.update(dsize)
                        continue

                    # Download unless already present and intact.
                    if fpath.is_file() and assert_sha256sum(fpath, dhash):
                        if progress:
                            pbar.update(dsize)
                    else:
                        # Attempt download with up to _RETRIES tries
                        success = False
                        remaining = _RETRIES
                        last_error: Exception | None = None
                        # Bytes already on disk, to resume from
                        resume = fpath.stat().st_size if fpath.is_file() else 0
                        # Bytes of this file counted in pbar
                        counted = 0
                        while not success and remaining > 0:
                            # Not resumable: a range past the end gives a 416
                            if resume >= dsize:
                                fpath.unlink(missing_ok=True)
                                resume = 0
                            if resume == 0 and counted:
                                # Starting over: uncount discarded bytes
                                if progress:
                                    pbar.update(-counted)
                                counted = 0
                            try:
                                res = session.get(
                                    durl,
                                    stream=True,
                                    verify=True,
                                    timeout=_TIMEOUT,
                                    headers={'Range': f'bytes={resume}-'} if resume else {},
                                )
                                res.raise_for_status()
                                # A 200 means the range was ignored: start over
                                resuming = resume > 0 and res.status_code == 206
                                if progress:
                                    pbar.update((resume if resuming else 0) - counted)
                                counted = resume if resuming else 0
                                with open(fpath, 'ab' if resuming else 'wb') as fh:
                                    for chunk in res.iter_content(chunk_size=_CHUNKSIZE):
                                        fh.write(chunk)
                                        counted += len(chunk)
                                        if progress:
                                            pbar.update(len(chunk))
                                        if progress_queue is not None:
                                            _drain_progress_queue()
                                success = assert_sha256sum(fpath, dhash)
                                last_error = None
                            except requests.exceptions.RequestException as err:
                                # Timed out, stalled or failed mid-stream.
                                success = False
                                last_error = err

                            if not success:
                                remaining -= 1
                                status = getattr(
                                    getattr(last_error, 'response', None), 'status_code', None,
                                )
                                if last_error is None:
                                    # Complete but wrong: nothing worth resuming
                                    reason = f'SHA256 mismatch for {dname}. '
                                    keep_partial = False
                                elif status == 416:
                                    reason = f'Resume range rejected for {dname}. '
                                    keep_partial = False
                                else:
                                    reason = f'Connection error downloading {dname}: {last_error}. '
                                    keep_partial = True
                                if keep_partial:
                                    # Whatever arrived is a valid prefix
                                    resume = fpath.stat().st_size if fpath.is_file() else 0
                                else:
                                    fpath.unlink(missing_ok=True)
                                    resume = 0
                                if progress:
                                    if remaining <= 0:
                                        nxt = f'All {_RETRIES} attempts failed.'
                                    elif 0 < resume < dsize:
                                        nxt = (f'Resuming from {resume / 1e6:,.0f} MB '
                                               f'({remaining} left).')
                                    else:
                                        nxt = f'Retrying ({remaining} left).'
                                    pbar.write(reason + nxt)

                        if not success:
                            # pbar is left open on purpose, see the except handler below
                            raise OSError(f'Download failed for {dname}') from last_error

                    # Extract ZIP archives in-place
                    if dname.endswith('.zip'):
                        dest = fpath.parent
                        with zipfile.ZipFile(fpath) as zh:
                            for name in zh.namelist():
                                zh.extract(name, dest)
                        fpath.unlink()
                        continue

                    # Queue this file for conversion right away
                    if not keep_xz and parquet_path is not None:
                        if not metadata_loaded:
                            # data_types.json is already extracted
                            schemas = load_data_type_schemas(papyrus_version_root, version=pv)
                            size_file = papyrus_version_root.join(name='data_size.json')
                            if size_file.is_file():
                                # data_size.json is always written as a JSON object.
                                sizes = cast(dict, read_jsonfile(size_file))
                                # Sum per-ftype row counts into the real total,
                                # unless any is unknown (avoid understating it).
                                if progress and converting_pbar is not None and to_convert_ftypes:
                                    per_file_rows = [
                                        _size_for_ftype(sizes, ft, sha)
                                        for ft, sha in to_convert_ftypes
                                    ]
                                    if all(n is not None for n in per_file_rows):
                                        # reset() syncs the widget's max too, unlike plain `.total =`.
                                        converting_pbar.reset(total=sum(per_file_rows))
                            metadata_loaded = True
                        schema_key = _SCHEMA_KEY_BY_FTYPE.get(ftype)
                        _enqueue({
                            'fpath': fpath,
                            'parquet_path': parquet_path,
                            'schema_overrides': schemas.get(schema_key),
                            # Dtype of columns absent from the schema
                            'default_dtype': data_type_section_default(schema_key)
                                             if schema_key else None,
                            'null_values': _NULL_VALUES_BY_FTYPE.get(ftype),
                            'dictionary_columns': _dictionary_columns(ftype, schema_key),
                            'total_rows': _size_for_ftype(sizes, ftype, dhash),
                            # ftype, as filenames overflow the bar width
                            'desc': f'Converting {ftype}',
                        })
        except BaseException:
            # Stop the converter and close bars bottom-up (for tqdm), then re-raise
            if converter_process is not None:
                if task_queue is None:
                    raise RuntimeError('task_queue not created') from None
                _enqueue(_CONVERSION_DONE)
                _wait_for_converter()
            # Also closes the bar of an inline conversion
            _close_converting_pbar(success=False)
            if progress:
                pbar.close()
            raise

        if converter_process is not None:
            # Wait for pending conversions
            if task_queue is None:
                raise RuntimeError('task_queue not created')
            if error_queue is None:
                raise RuntimeError('error_queue not created')
            _enqueue(_CONVERSION_DONE)
            _wait_for_converter()
            error = error_queue.get()
            _close_converting_pbar(success=error is None)
            if error is not None:
                if progress:
                    pbar.close()
                raise RuntimeError(f'Parquet conversion failed: {error}')
        elif not keep_xz:
            # Inline conversions are already done
            _close_converting_pbar(success=True)

        if progress:
            pbar.close()

        # Register this version in the local versions.json
        _update_versions_json(papyrus_root, pv, add=True)


def remove_papyrus(
        outdir: str | Path | None = None,
        version: str | list[str] = 'latest',
        papyruspp: bool = False,
        bioactivities: bool = False,
        proteins: bool = False,
        nostereo: bool = True,
        stereo: bool = False,
        structures: bool = False,
        descriptors: str | list[str] = 'all',
        other_files: bool = False,
        version_root: bool = False,
        papyrus_root: bool = False,
        force: bool = False,
        progress: bool = True,
        all_revisions: bool = False,
) -> None:
    """Remove locally downloaded Papyrus data.

    :param outdir: directory where Papyrus data is stored
        (default: pystow's directory)
    :param version: version(s) whose files should be removed; accepts the
        same values as :func:`download_papyrus`
    :param papyruspp: remove the Papyrus++ bioactivity file
    :param bioactivities: remove the full bioactivity file(s)
    :param proteins: remove the protein-targets file
    :param nostereo: consider 2D (no stereochemistry) files
    :param stereo: consider 3D (with stereochemistry) files
    :param structures: remove structure files
    :param descriptors: descriptor type(s) to remove; ``'all'`` removes every
        descriptor file
    :param other_files: remove metadata files (LICENSE, README, data_types,
        data_size)
    :param version_root: wipe the entire directory for the specified
        version(s); prompts for confirmation unless *force* is True
    :param papyrus_root: wipe all Papyrus data; prompts for confirmation
        unless *force* is True
    :param force: skip interactive confirmation prompts
    :param progress: display progress bars and status messages
    :param all_revisions: when False (default), ``'all'`` and two-part alias
        strings expand to only the latest revision of each version; when True,
        all revisions present in the links file are included
    """
    _set_root_folder(outdir)

    files = get_papyrus_links()
    versions = _resolve_versions(version, files, all_revisions=all_revisions)

    if not isinstance(descriptors, list):
        descriptors = [descriptors]

    papyrus_root_mod = pystow.module('papyrus')

    # Nuclear option: wipe everything
    if papyrus_root:
        if not force:
            confirmation = input(
                'Confirm the removal of ALL Papyrus data and versions (Y/N): ',
            )
            if confirmation != 'Y':
                print('Removal was aborted.')
                return
        shutil.rmtree(papyrus_root_mod.base)
        if progress:
            print('All Papyrus data was successfully removed.')
        return

    for pv in versions:
        version_files = _get_version_files(files, pv)
        papyrus_version_root = pystow.module('papyrus', pv.pystow_path_key)

        # Per-version nuclear option: wipe one version folder
        if version_root:
            if not force:
                confirmation = input(
                    f'Confirm the removal of version {pv} of Papyrus data (Y/N): ',
                )
                if confirmation != 'Y':
                    print('Removal was aborted.')
                    continue
            shutil.rmtree(papyrus_version_root.base)
            if progress:
                print(f'Version {pv} of Papyrus was successfully removed.')
            _update_versions_json(papyrus_root_mod, pv, add=False)
            continue

        # Build the set of logical file-type keys to remove
        removal: set = set()

        if papyruspp:
            removal.add('papyrus++')
        if bioactivities and nostereo:
            removal.add('2D_papyrus')
        if bioactivities and stereo:
            removal.add('3D_papyrus')
        if proteins:
            removal.add('proteins')
        if structures and nostereo:
            removal.add('2D_structures')
        if structures and stereo:
            removal.add('3D_structures')
        if nostereo and ('mold2' in descriptors or 'all' in descriptors):
            removal.add('2D_mold2')
        if nostereo and ('cddd' in descriptors or 'all' in descriptors):
            removal.add('2D_cddd')
        if nostereo and ('mordred' in descriptors or 'all' in descriptors):
            removal.add('2D_mordred')
        if stereo and ('mordred' in descriptors or 'all' in descriptors):
            removal.add('3D_mordred')
        if nostereo and ('fingerprint' in descriptors or 'all' in descriptors):
            removal.add('2D_fingerprint')
        if stereo and ('fingerprint' in descriptors or 'all' in descriptors):
            removal.add('3D_fingerprint')
        if 'unirep' in descriptors or 'all' in descriptors:
            removal.add('proteins_unirep')
        if 'prodec' in descriptors or 'all' in descriptors:
            removal.add('proteins_prodec')
        if other_files:
            removal.update({'data_types', 'data_size', 'readme', 'license'})

        # Restrict to keys that actually exist in this version's link table
        removal = {ft for ft in removal if ft in version_files}

        # Determine which files are present on disk and calculate size
        total = 0
        present: list[str] = []  # ftypes confirmed to exist on disk

        for ftype in list(removal):
            ftype_data = version_files[ftype]
            # Multi-entry types (chunked archives) are handled uniformly
            all_entries_exist = True
            ftype_size = 0
            for entry in _iter_entries(ftype_data):
                fpath = _file_path(papyrus_version_root, ftype, entry['name'])
                if fpath.is_file():
                    ftype_size += entry['size']
                else:
                    all_entries_exist = False
            if all_entries_exist:
                total += ftype_size
                present.append(ftype)

        if progress:
            print(
                f'Number of files to be removed: {len(present)}\n'
                f'Total size: {tqdm.format_sizeof(total)}B',
            )

        if not present:
            continue

        # Remove files
        if progress:
            pbar = tqdm(
                total=total,
                desc=f'Removing version {pv}',
                unit='B',
                unit_scale=True,
                ncols=notebook_safe_ncols(PBAR_NCOLS),
            )

        for ftype in present:
            for entry in _iter_entries(version_files[ftype]):
                fpath = _file_path(papyrus_version_root, ftype, entry['name'])
                # Defensive: every entry was confirmed present just above
                if not fpath.is_file():  # pragma: no cover
                    if progress:
                        pbar.update(entry['size'])
                    continue
                fpath.unlink()
                if progress:
                    pbar.update(entry['size'])

        if progress:
            pbar.close()

        # Update the local versions.json registry if all bioactivity data
        # is gone (conservative: only deregister when the root folder is empty)
        remaining_files = [
            f for f in papyrus_version_root.base.iterdir()
            if not f.name.startswith('.')
        ]
        if not remaining_files:
            _update_versions_json(papyrus_root_mod, pv, add=False)
