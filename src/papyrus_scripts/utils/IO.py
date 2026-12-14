# -*- coding: utf-8 -*-

"""IO functions."""

from __future__ import annotations

import builtins
import contextlib
import ctypes
import gzip
import hashlib
import importlib
import inspect
import json
import lzma
import os
import re
import shutil
import signal
import sys
import time
import uuid
import warnings
from collections import namedtuple
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pystow
import requests
from requests.adapters import HTTPAdapter, Retry
from tqdm.auto import tqdm

try:
    import xz_to_parquet as _x2p
except ImportError:  # pragma: no cover
    _x2p = None  # falls back to pandas

#: Identifiable default, per API etiquette for scientific APIs (RCSB PDB,
#: UniProt, ...): lets them contact us if a script misbehaves.
_DEFAULT_USER_AGENT = 'papyrus-scripts/{version} (+https://github.com/OlivierBeq/Papyrus-scripts)'

#: Static fallback for the randomised path, only used if fake_useragent's
#: bundled browser data can't be loaded (e.g. broken install).
_FALLBACK_USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
)

#: Lazily instantiated so import never blocks on fake_useragent's own init,
#: and its cost is only paid if the randomised fallback actually triggers.
_user_agent_factory: Any | None = None

#: Status codes suggesting the request was rejected/throttled based on how
#: it looks, not a transient server error - worth retrying with a new UA.
_BLOCKED_STATUS_CODES = frozenset({403, 429})


#: Width of progress bars
PBAR_NCOLS: int = 100


#: Attempts and delay (s) of replace_with_retry
_REPLACE_ATTEMPTS = 10
_REPLACE_DELAY = 0.5


def replace_with_retry(
        source: str | Path,
        target: str | Path,
        attempts: int = _REPLACE_ATTEMPTS,
        delay: float = _REPLACE_DELAY,
) -> None:
    """Rename *source* onto *target*, retrying while the file is locked.

    :param source: file to move
    :param target: path to replace
    :param attempts: number of attempts
    :param delay: seconds between attempts
    :raises OSError: if the last attempt fails
    """
    source, target = Path(source), Path(target)
    for attempt in range(1, attempts + 1):
        try:
            source.replace(target)
        except PermissionError as exc:
            if attempt == attempts:
                raise PermissionError(
                    exc.errno,
                    f'Could not put {source.name} in place of {target.name} after '
                    f'{attempts} attempts ({exc.strerror}). Something still holds one '
                    f'of them open - close any program reading {target}, and any '
                    f'leftover handle on it in this session.',
                    str(source), getattr(exc, 'winerror', None), str(target),
                ) from exc
            time.sleep(delay)
        else:
            return


class InterruptWatcher:
    """Records a Ctrl-C that Python did not see."""

    def __init__(self) -> None:
        """Start with no Ctrl-C recorded."""
        self._requested = False

    @property
    def requested(self) -> bool:
        """Whether Ctrl-C has been pressed since the last :meth:`check`."""
        return self._requested

    def request(self) -> None:
        """Record a Ctrl-C."""
        self._requested = True

    def check(self) -> None:
        """Raise KeyboardInterrupt if Ctrl-C has been pressed."""
        if self._requested:
            self._requested = False
            raise KeyboardInterrupt


def rearm_python_interrupt() -> None:
    """Restore Python's SIGINT handler, which RDKit replaces without restoring."""
    try:
        handler = signal.getsignal(signal.SIGINT)
        if callable(handler):
            signal.signal(signal.SIGINT, handler)
    except (ValueError, OSError, TypeError):
        # Not the main thread, or no signal support
        pass


#: Windows console stop events
_CTRL_C_EVENT = 0
_CTRL_BREAK_EVENT = 1


@contextlib.contextmanager
def watch_for_interrupt() -> Iterator[InterruptWatcher]:
    """Catch Ctrl-C even while RDKit holds the interrupt signal (Windows only).

    :returns: the watcher, whose check() raises it
    """
    watcher = InterruptWatcher()
    kernel32 = None
    listening = None
    if sys.platform == 'win32':
        from ctypes import wintypes  # only importable on Windows

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wintypes.BOOL]
        kernel32.SetConsoleCtrlHandler.restype = wintypes.BOOL

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
        def _on_console_event(event: int) -> bool:
            if event in (_CTRL_C_EVENT, _CTRL_BREAK_EVENT):
                watcher.request()
            return False  # pass it on to Python

        # Fails if there is no console
        if kernel32.SetConsoleCtrlHandler(_on_console_event, True):
            listening = _on_console_event
    try:
        yield watcher
    finally:
        if listening is not None:
            kernel32.SetConsoleCtrlHandler(listening, False)
        rearm_python_interrupt()


def notebook_safe_ncols(ncols: int | None) -> int | None:
    """Return *ncols*, or ``None`` if ``tqdm.auto`` resolved to the notebook widget backend.

    tqdm.notebook treats ``ncols`` as a pixel width, not a character count,
    so a terminal-sized value squashes the widget. MRO check is needed since
    tqdm.auto's notebook class subclasses tqdm_notebook but reports
    ``__module__ == 'tqdm.auto'``.
    """
    from tqdm.notebook import tqdm_notebook
    if issubclass(tqdm, tqdm_notebook):
        return None
    return ncols


def widen_indeterminate_notebook_bar(pbar) -> None:
    """Undo tqdm.notebook's 20px widget width for a bar with no known total yet."""
    from tqdm.notebook import tqdm_notebook
    if not isinstance(pbar, tqdm_notebook) or pbar.total:
        return
    container = getattr(pbar, 'container', None)
    if container is not None and len(container.children) > 1:
        container.children[1].layout.width = ''


def get_user_agent(randomize: bool = False) -> str:
    """Return a User-Agent string to send with requests to external APIs.

    :param randomize: if ``True``, return a randomised, up-to-date browser
        User-Agent (via ``fake_useragent``) instead of the default
        identifiable ``papyrus-scripts/...`` string. Falls back to a static
        modern-browser string if ``fake_useragent`` cannot supply one (e.g.
        corrupted/missing bundled browser data).
    """
    if not randomize:
        from .. import __version__
        return _DEFAULT_USER_AGENT.format(version=__version__)
    global _user_agent_factory
    try:
        if _user_agent_factory is None:
            from fake_useragent import UserAgent
            _user_agent_factory = UserAgent()
        return _user_agent_factory.random
    except Exception:
        return _FALLBACK_USER_AGENT


def _make_ua_fallback_hook(session: requests.Session) -> Callable[..., requests.Response]:
    """Build a response hook that retries a blocked (403/429) request once with a randomised User-Agent.

    If the retry succeeds, *session*'s default header is updated so later
    requests on the same session skip straight to the working UA.
    """
    def hook(response: requests.Response, **kwargs) -> requests.Response:
        request = response.request
        if response.status_code not in _BLOCKED_STATUS_CODES or request.headers.get('X-Papyrus-UA-Retried'):
            return response
        retry_request = request.copy()
        retry_request.headers['User-Agent'] = get_user_agent(randomize=True)
        retry_request.headers['X-Papyrus-UA-Retried'] = '1'
        retried = session.send(retry_request, **kwargs)
        if retried.ok:
            session.headers['User-Agent'] = retry_request.headers['User-Agent']
        retried.history.append(response)
        return retried
    return hook


def new_session(retries: int = 5, backoff_factor: float = 0.25,
                 status_forcelist: tuple[int, ...] = (500, 502, 503, 504)) -> requests.Session:
    """Return a :class:`requests.Session` with retries and an identifiable User-Agent.

    Reusing one session across repeated requests to the same host keeps the
    underlying TCP connection(s) alive instead of reconnecting (and
    re-handshaking TLS) on every call.

    Starts with an identifiable ``papyrus-scripts/...`` User-Agent; on a
    blocked (403/429) response, retries once with a randomised browser-like
    UA and keeps using it for the rest of the session if that unblocks things.

    :param retries: total number of retries for failed requests
    :param backoff_factor: backoff factor applied between retry attempts
    :param status_forcelist: HTTP status codes that trigger a retry
    """
    session = requests.Session()
    session.headers.update({'User-Agent': get_user_agent()})
    session.hooks['response'].append(_make_ua_fallback_hook(session))
    adapter = HTTPAdapter(max_retries=Retry(
        total=retries, backoff_factor=backoff_factor, status_forcelist=list(status_forcelist),
        # default excludes POST; our POST calls are idempotent, so retry them too
        allowed_methods=frozenset(Retry.DEFAULT_ALLOWED_METHODS | {'POST'}),
    ))
    session.mount('https://', adapter)
    session.mount('http://', adapter)
    return session


def sha256sum(filename: str | Path, blocksize: int = 65536) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(filename, "rb") as fh:
        for block in iter(lambda: fh.read(blocksize), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_sha256sum(filename: str | Path, sha256: str, blocksize: int = 65536) -> bool:
    """Return True if the file's SHA-256 matches *sha256*, False otherwise.

    :param filename: path to the file to check
    :param sha256: expected 64-character hex digest
    :param blocksize: read block size in bytes
    :raises ValueError: if *sha256* is not a 64-character string
    """
    if not (isinstance(sha256, str) and len(sha256) == 64):
        raise ValueError(f"SHA256 must be a 64-character hex string, got: {sha256!r}")
    return sha256sum(filename, blocksize) == sha256


def write_jsonfile(data: object, json_outfile: str | Path) -> None:
    """Serialise *data* to *json_outfile* with readable indentation."""
    with open(json_outfile, 'w') as fh:
        json.dump(data, fh, indent=4)


def read_jsonfile(json_infile: str | Path) -> dict | list:
    """Deserialise *json_infile* and return the resulting object.

    Returns an empty dict if the file does not exist.
    """
    if not Path(json_infile).is_file():
        return {}
    with open(json_infile) as fh:
        return json.load(fh)


class TypeEncoder(json.JSONEncoder):
    """Custom JSON encoder that serialises Python type objects as values."""

    def default(self, obj):
        """Add support if value is a type."""
        if isinstance(obj, type):
            return {
                '__type__': {
                    'module': inspect.getmodule(obj).__name__,
                    'type': obj.__name__,
                },
            }
        return json.JSONEncoder.default(self, obj)


class TypeDecoder(json.JSONDecoder):
    """Custom JSON decoder that deserialises Python type objects from values."""

    def __init__(self, *args, **kwargs):
        """Set object_hook to :meth:`object_hook` so types are deserialised on load."""
        super().__init__(*args, object_hook=self.object_hook, **kwargs)

    def object_hook(self, obj):
        """Handle types."""
        if '__type__' not in obj:
            return obj
        module = obj['__type__']['module']
        type_ = obj['__type__']['type']
        if module == 'builtins':
            # NB: the bare `__builtins__` global is a dict (not the `builtins`
            # module) in every module except __main__, so it must not be used
            # here - it would raise AttributeError for any builtin type.
            return getattr(builtins, type_)
        return getattr(importlib.import_module(module), type_)


_BUILTIN_TO_POLARS: dict = {
    str:   pl.Utf8,
    float: pl.Float64,
    int:   pl.Int64,
    bool:  pl.Boolean,
}

_NUMPY_TO_POLARS: dict = {
    np.float32: pl.Float32,
    np.float64: pl.Float64,
    np.int8:    pl.Int8,
    np.int16:   pl.Int16,
    np.int32:   pl.Int32,
    np.int64:   pl.Int64,
    np.uint8:   pl.UInt8,
    np.uint16:  pl.UInt16,
    np.uint32:  pl.UInt32,
    np.uint64:  pl.UInt64,
    np.bool_:   pl.Boolean,
    np.str_:    pl.Utf8,
    np.object_: pl.Utf8,
}

#: Map of data_types.json dtype names to Polars dtypes
_TYPE_NAME_TO_POLARS: dict = {
    'str':     pl.Utf8,
    'object':  pl.Utf8,
    'float':   pl.Float64,
    'int':     pl.Int64,
    'bool':    pl.Boolean,
    'float32': pl.Float32,
    'float64': pl.Float64,
    'int8':    pl.Int8,
    'int16':   pl.Int16,
    'int32':   pl.Int32,
    'int64':   pl.Int64,
    'uint8':   pl.UInt8,
    'uint16':  pl.UInt16,
    'uint32':  pl.UInt32,
    'uint64':  pl.UInt64,
}


def to_polars_dtype(t: Any) -> type[pl.DataType]:
    """Convert a Python builtin/NumPy type, or its lowercase name as a string, to the nearest Polars dtype."""
    if isinstance(t, str):
        return _TYPE_NAME_TO_POLARS.get(t, pl.Utf8)
    if t in _BUILTIN_TO_POLARS:
        return _BUILTIN_TO_POLARS[t]
    for np_type, pl_type in _NUMPY_TO_POLARS.items():
        if t is np_type or (isinstance(t, type) and issubclass(t, np_type)):
            return pl_type
    return pl.Utf8


def to_polars_schema(dtypes: dict) -> dict:
    """Convert a ``{col: python_type}`` map to a ``{col: polars_dtype}`` schema."""
    return {col: to_polars_dtype(t) for col, t in dtypes.items()}


#: Column dtypes correcting those shipped with releases
_DATA_TYPES_FILE = Path(__file__).parent / 'data_types.json'

#: Parsed _DATA_TYPES_FILE
_DATA_TYPES_CACHE: dict | None = None

#: Parsed data_types.json of releases, by path
_RELEASE_TYPES_CACHE: dict[Path, dict] = {}


def _data_types_doc() -> dict:
    """Return the parsed _DATA_TYPES_FILE."""
    global _DATA_TYPES_CACHE
    if _DATA_TYPES_CACHE is None:
        with open(_DATA_TYPES_FILE, encoding='utf-8') as fh:
            _DATA_TYPES_CACHE = json.load(fh)
    return _DATA_TYPES_CACHE


def _release_key(
        source_module: pystow.Module | None,
        version: str | PapyrusVersion | None,
) -> str | None:
    """Return the release key to resolve dtypes for, e.g. '2022.11.4'."""
    if version is not None:
        return version.pystow_path_key if isinstance(version, PapyrusVersion) else str(version)
    if source_module is not None:
        # Folder named after the release
        return Path(source_module.base).name
    return None


def _release_types_path(
        source_module: pystow.Module | None,
        version: str | PapyrusVersion | None,
) -> Path | None:
    """Return the path of a release's own data_types.json, or None."""
    if source_module is not None:
        return Path(source_module.base) / 'data_types.json'
    release = _release_key(None, version)
    if release is None:
        return None
    # Do not create the data directory
    return pystow.join('papyrus', release, name='data_types.json', ensure_exists=False)


def _load_release_types(path: Path | None) -> dict | None:
    """Return a release's own data_types.json, or None if unreadable."""
    if path is None:
        return None
    if path not in _RELEASE_TYPES_CACHE:
        try:
            with open(path, encoding='utf-8') as fh:
                loaded = json.load(fh)
        except (OSError, ValueError):
            # Not cached: the file may appear later
            return None
        _RELEASE_TYPES_CACHE[path] = loaded if isinstance(loaded, dict) else {}
    return _RELEASE_TYPES_CACHE[path]


def load_data_type_schemas(
        source_module: pystow.Module | None = None,
        version: str | PapyrusVersion | None = None,
) -> dict:
    """Return {section: {col: polars_dtype}} for one Papyrus release.

    :param source_module: pystow module of the release
    :param version: the release, if not *source_module*'s
    """
    doc = _data_types_doc()
    release = _release_key(source_module, version)
    if release is not None and release not in doc.get('releases', []):
        warnings.warn(
            f"No dtype corrections audited for Papyrus version '{release}'; the ones "
            f'recorded for the known releases are applied to it unchanged. Upgrade '
            f'papyrus-scripts if this version is newer than the installed release index.',
            RuntimeWarning,
            stacklevel=2,
        )

    sections = doc['sections']
    released: dict = {}
    if any(spec.get('from_release') for spec in sections.values()):
        path = _release_types_path(source_module, version)
        loaded = _load_release_types(path)
        if loaded is None and path is not None:
            warnings.warn(
                'Papyrus publishes the per-column dtypes of its descriptor files in '
                "the release's own data_types.json, which is not in the data folder; "
                'mold2 and mordred columns fall back to Float64. Download the release '
                'again to restore the dtypes it was published with.',
                RuntimeWarning,
                stacklevel=2,
            )
        released = loaded or {}

    schemas: dict[str, dict] = {}
    for section, spec in sections.items():
        columns: dict[str, Any] = {}
        if spec.get('from_release'):
            shipped = released.get(section)
            if isinstance(shipped, dict):
                drop  = set(spec.get('drop', ()))
                remap = spec.get('remap', {})
                for col, name in shipped.items():
                    if col not in drop:
                        columns[col] = to_polars_dtype(remap.get(name, name))
        for name, cols in spec.get('columns', {}).items():
            columns.update(dict.fromkeys(cols, to_polars_dtype(name)))
        schemas[section] = columns
    return schemas


def data_type_section_default(section: str) -> type[pl.DataType] | None:
    """Return the dtype of *section*'s unlisted columns.

    :param section: data_types.json section name
    """
    spec = _data_types_doc()['sections'].get(section)
    if spec is None or 'default' not in spec:
        return None
    return to_polars_dtype(spec['default'])


def data_type_section_dictionary(section: str) -> list[str] | None:
    """Return *section*'s columns to dictionary-encode, or None.

    :param section: data_types.json section name
    """
    spec = _data_types_doc()['sections'].get(section)
    if spec is None:
        return None
    columns = spec.get('dictionary')
    return list(columns) if columns else None


def enough_disk_space(destination: str | Path, required: int, margin: float = 0.10) -> bool:
    """Check whether *destination*'s drive has enough headroom.

    :param destination: folder (or file path) whose drive is checked
    :param required: bytes that will be written
    :param margin: fraction of total capacity to keep free after writing
    """
    total, _, free = shutil.disk_usage(destination)
    return free - required > margin * total


def get_disk_space(destination: str | Path) -> int:
    """Return free bytes on the drive containing *destination*.

    :param destination: folder to check
    """
    _, _, free = shutil.disk_usage(destination)
    return free


def get_papyrus_links(offline: bool = False) -> dict:
    """Return the mapping of Papyrus version -> file metadata.

    When *offline* is False the function attempts to refresh the local
    ``links.json`` cache from GitHub before returning its contents.

    :param offline: skip the network request and use the cached file only
    """
    local_file = Path(__file__).parent / 'links.json'
    if not offline:
        url = "https://raw.githubusercontent.com/OlivierBeq/Papyrus-scripts/db-links/links.json"
        try:
            response = new_session().get(url, verify=True)
            response.raise_for_status()
            tmp_file = local_file.with_name(local_file.name + '.tmp')
            tmp_file.write_text(response.text)
            tmp_file.replace(local_file)
        except requests.exceptions.RequestException:
            pass  # fall through to the cached copy
    with open(local_file) as fh:
        return json.load(fh)


def get_papyrus_aliases(offline: bool = False) -> pd.DataFrame:
    """Return the DataFrame of Papyrus version aliases.

    When *offline* is False the function attempts to refresh the local
    ``aliases.json`` cache from GitHub before returning its contents.

    :param offline: skip the network request and use the cached file only
    """
    local_file = Path(__file__).parent / 'aliases.json'
    if not offline:
        url = "https://raw.githubusercontent.com/OlivierBeq/Papyrus-scripts/db-links/aliases.json"
        try:
            response = new_session().get(url, verify=True)
            response.raise_for_status()
            tmp_file = local_file.with_name(local_file.name + '.tmp')
            tmp_file.write_text(response.text)
            tmp_file.replace(local_file)
        except requests.exceptions.RequestException:
            pass  # fall through to the cached copy
    return pd.read_json(
        local_file,
        orient='split',
        dtype={
            'version': 'str',
            'alias': 'str',
            'revision': 'str',
            'chembl_version': 'str',
        },
    )


class PapyrusVersion:
    """Represents a specific release of the Papyrus dataset.

    Built from an old ('05.4') or new ('2022.04') version string, 'latest', or
    source-inclusion flags. Canonical form: '<alias>.<revision>', e.g. '2022.04.2'.
    """

    #: Class-level alias table, loaded once from the local cache.
    aliases: pd.DataFrame = get_papyrus_aliases(offline=True)

    #: Attributes attached dynamically (via ``setattr``) during ``__init__``
    #: from the matched row of ``aliases`` - declared here purely so static
    #: type checkers know they exist.
    _version: str
    _version_old_fmt: str
    revision: str

    def __init__(
            self,
            version: str | None = None,
            revision: str | None = None,
            chembl_version: int | None = None,
            chembl: bool | None = None,
            excape: bool | None = None,
            sharma: bool | None = None,
            christmann: bool | None = None,
            klaeger: bool | None = None,
            merget: bool | None = None,
            pickett: bool | None = None,
    ):
        """Determine the Papyrus version based on provided information.

        :param version: version string in old (``'05.4'``) or new
            (``'2022.04'``) format, or ``'latest'``
        :param revision: revision number of the desired Papyrus version
        :param chembl_version: ChEMBL release number used to select a version
        :param chembl: whether ChEMBL is included in the desired version
        :param excape: whether ExCAPE-DB is included
        :param sharma: whether the Sharma et al. dataset is included
        :param christmann: whether the Christmann-Franck et al. dataset is included
        :param klaeger: whether the Klaeger et al. dataset is included
        :param merget: whether the Merget et al. dataset is included
        :param pickett: whether the Pickett et al. dataset is included
        """
        if version is not None:
            if version.lower() == 'latest':
                # Highest alias first, then its highest revision
                latest_alias = self.aliases['alias'].max()
                # revision is a string column; compare numerically so e.g. '10' > '9'
                latest_rev = max(
                    self.aliases[self.aliases['alias'] == latest_alias]['revision'], key=int,
                )
                query = f'alias == "{latest_alias}" and revision == "{latest_rev}"'
            elif version.count('.') == 2:
                if revision is not None:
                    raise ValueError(
                        'Revision number provided too many times '
                        '(as `revision` and as part of `version`)',
                    )
                parts = version.split('.')
                split_version = '.'.join(parts[:2])
                split_revision = parts[2]
                # Revision is stored as a string column; quote the literal so the
                # pandas query does a string comparison instead of int comparison.
                query = (
                    f'(version == "{split_version}" or alias == "{split_version}") '
                    f'and (revision == "{split_revision}")'
                )
            elif revision is not None:
                query = (
                    f'(version == "{version}" or alias == "{version}") '
                    f'and (revision == "{revision}")'
                )
            else:
                matches = self.aliases[
                    (self.aliases['version'] == version) | (self.aliases['alias'] == version)
                ]
                # Warn only if several revisions exist
                if matches['revision'].nunique() > 1:
                    warnings.warn('Revision number not provided; latest revision selected.', stacklevel=2)
                latest_rev = max(matches['revision'], key=int)
                query = (
                    f'(version == "{version}" or alias == "{version}") '
                    f'and (revision == "{latest_rev}")'
                )
        else:
            predicates: list[str] = []
            for flag, col in [
                (chembl_version, 'chembl_version'),
                (revision, 'revision'),
            ]:
                if flag is not None:
                    predicates.append(f'{col} == "{flag}"')
            for flag, col in [
                (chembl, 'chembl'),
                (excape, 'excape'),
                (sharma, 'sharma'),
                (christmann, 'christmann'),
                (klaeger, 'klaeger'),
                (merget, 'merget'),
                (pickett, 'pickett'),
            ]:
                if flag:
                    predicates.append(col)
            query = ' and '.join(predicates)

        subset = self.aliases.query(query) if query else self.aliases

        if subset.empty:
            # For 3-part canonical strings (e.g. '2022.04.1'), aliases.json may only
            # carry the latest revision.  Fall back to the alias row and override the
            # revision so older revisions can still be constructed.
            _fallback_handled = False
            if version is not None and version.count('.') == 2:
                parts = version.split('.')
                split_alias = '.'.join(parts[:2])
                split_revision = parts[2].lstrip('0')
                alias_rows = self.aliases[
                    (self.aliases['version'] == split_alias) | (self.aliases['alias'] == split_alias)
                ]
                if not alias_rows.empty:
                    row = alias_rows.iloc[0].copy()
                    if int(row['revision']) < int(split_revision):
                        raise ValueError(f'Revision {split_revision} is not available for version {row["alias"]}. '
                                         f'Latest revision: {row["revision"]}.')
                    row['revision'] = split_revision
                    subset = pd.DataFrame([row])
                    _fallback_handled = True
            if not _fallback_handled:
                raise ValueError('No Papyrus version matches the supplied information.')
        if len(subset) > 1:
            raise ValueError(
                'The supplied information matches multiple versions:\n\n'
                + str(
                    subset.drop(columns='version')
                    .rename(columns={'alias': 'version'})
                    .set_index('version'),
                )
                + '\n\nNarrow your criteria to select a single version.',
            )

        self.params: dict = {}
        for key, value in subset.squeeze().to_dict().items():
            if key not in ('version', 'alias', 'revision'):
                self.params[key] = value
            else:
                attr = (
                    '_version_old_fmt' if key == 'version'
                    else ('_version' if key == 'alias' else key)
                )
                setattr(self, attr, str(value))

        # True only when the caller passed an old-format string (e.g. '05.4').
        # Used by pystow_path_key to preserve backward-compatible folder names.
        self._input_is_old_fmt: bool = (
            version is not None
            and version in self.aliases['version'].values
        )

    @property
    def version(self) -> str:
        """Canonical version string ``'<alias>.<revision>'``, e.g. ``'2022.04.2'``."""
        return f'{self._version}.{self.revision}'

    @property
    def version_old_fmt(self) -> str:
        """Old-style version string (e.g. ``'05.4'``); only used internally for pystow path construction."""
        return self._version_old_fmt

    @property
    def pystow_path_key(self) -> str:
        """Key for the pystow directory that stores this version's files.

        Returns the old-format string (e.g. ``'05.4'``) when the version was
        originally specified in old format - preserving the on-disk layout
        created by the previous PyPI release.  Otherwise returns the canonical
        new-format string (e.g. ``'2022.04.2'``), which always includes the
        revision number so that different revisions of the same alias never
        share a folder.
        """
        return self._version_old_fmt if self._input_is_old_fmt else self.version

    @property
    def is_latest(self) -> bool:
        """Return True if this is the most recent version in the known releases table."""
        latest_alias = self.aliases['alias'].max()
        latest_rev = max(self.aliases[self.aliases['alias'] == latest_alias]['revision'], key=int)
        return self._version == latest_alias and self.revision == latest_rev

    @classmethod
    def get_versions(cls, root_folder: str | Path | None = None) -> pd.DataFrame:
        """Return a DataFrame of all known versions, annotated with download status.

        :param root_folder: directory that contains the Papyrus data tree
            (default: pystow's home directory)
        """
        dwnld_versions = get_downloaded_versions(root_folder)
        df = (
            cls.aliases
            .assign(version_long_fmt=cls.aliases['version'] + '.' + cls.aliases['revision'].astype(str))
            .rename(columns={'version': 'version_old_format', 'alias': 'version'})
            [['version_long_fmt', 'version', 'revision', 'version_old_format',
              'chembl', 'chembl_version', 'excape', 'sharma', 'christmann',
              'klaeger', 'merget', 'pickett']]
            .set_index('version_long_fmt')
        )
        return df.assign(
            downloaded=[PapyrusVersion(version=v) in dwnld_versions for v in df.index],
        )

    def is_downloaded(self, root_folder: str | Path | None = None) -> bool:
        """Return True if this version has been downloaded locally.

        :param root_folder: directory that contains the Papyrus data tree
            (default: pystow's home directory)
        """
        return self in get_downloaded_versions(root_folder)

    def _sort_key(self) -> list[int]:
        return [int(u) for u in self.version.split('.')]

    def __lt__(self, other: PapyrusVersion) -> bool:
        """Compare numerically component-by-component (not lexicographically)."""
        return self._sort_key() < other._sort_key()

    def __eq__(self, other: object) -> bool:
        """Compare by version+revision; a plain string is parsed first."""
        if isinstance(other, PapyrusVersion):
            return self.version == other.version and self.revision == other.revision
        if isinstance(other, str):
            return self == PapyrusVersion(other)
        return NotImplemented

    def __hash__(self) -> int:
        """Hash by version only (coarser than __eq__, which also checks revision)."""
        return hash(self.version)

    def __str__(self) -> str:
        """Return the version string."""
        return self.version

    def __repr__(self) -> str:
        """Return an unambiguous, eval-able-looking representation."""
        return f'<PapyrusVersion version={self.version}>'


def _sort_versions(versions: list[PapyrusVersion]) -> list[PapyrusVersion]:
    """Return *versions* sorted from oldest to newest."""
    return sorted(versions)


def get_online_versions() -> list[PapyrusVersion]:
    """Return all Papyrus versions available for download, oldest first."""
    links = get_papyrus_links()
    return _sort_versions([PapyrusVersion(version=v) for v in links.keys()])


def get_latest_online_version() -> PapyrusVersion:
    """Return the newest Papyrus version available for download."""
    return get_online_versions()[-1]


def version_file_types(
        version: str | PapyrusVersion,
        offline: bool = True,
) -> frozenset[str] | None:
    """Return the file types a Papyrus release ships, as named in links.json.

    :param version: release to look up
    :param offline: use the bundled links.json
    :returns: the file types, or None if the release is unknown
    """
    try:
        links = get_papyrus_links(offline=offline)
    except (OSError, ValueError):  # unreadable links.json
        return None
    pv = version if isinstance(version, PapyrusVersion) else PapyrusVersion(version=version)
    entry = links.get(pv.version)
    if entry is None:
        entry = links.get(pv.version_old_fmt)
    if not isinstance(entry, dict):
        return None
    # '__' keys are notices, not files
    return frozenset(key for key in entry if not key.startswith('__'))


def _set_root_folder(root_folder: str | Path | None = None):
    """Set the root folder for Papyrus data tree."""
    if root_folder is not None:
        os.environ['PYSTOW_HOME'] = str(Path(root_folder).resolve())
    elif os.environ.get('PYSTOW_HOME') is not None:
        del os.environ['PYSTOW_HOME']


def get_downloaded_versions(root_folder: str | Path | None = None) -> list[PapyrusVersion]:
    """Return all locally downloaded Papyrus versions, oldest first.

    :param root_folder: directory that contains the Papyrus data tree
        (default: pystow's home directory)
    """
    _set_root_folder(root_folder)
    # Do not create the data directory
    version_json = pystow.join('papyrus', name='versions.json', ensure_exists=False)
    # versions.json is always written as a JSON array (see _update_versions_json).
    raw_versions = cast(list, read_jsonfile(version_json))
    if not raw_versions:
        return []
    return _sort_versions([PapyrusVersion(version=v) for v in raw_versions])


def get_latest_downloaded_version(root_folder: str | Path | None = None) -> PapyrusVersion:
    """Return the newest locally downloaded Papyrus version.

    :param root_folder: directory that contains the Papyrus data tree
        (default: pystow's home directory)
    :raises IOError: if no version has been downloaded yet
    """
    versions = get_downloaded_versions(root_folder)
    if not versions:
        raise OSError('No Papyrus data found locally (did you download it first?)')
    return versions[-1]


def is_local_version_available(
        version: str | PapyrusVersion,
        root_folder: str | Path | None = None,
) -> bool:
    """Return True if *version* has been downloaded locally.

    :param version: version to check; accepts any form accepted by
        :class:`PapyrusVersion`
    :param root_folder: directory that contains the Papyrus data tree
        (default: pystow's home directory)
    """
    try:
        pv = version if isinstance(version, PapyrusVersion) else PapyrusVersion(version=version)
        return pv in get_downloaded_versions(root_folder)
    except (OSError, ValueError):
        return False


def process_data_version(
        version: str | PapyrusVersion,
        root_folder: str | Path | None = None,
) -> PapyrusVersion:
    """Validate *version* against locally available data and return a :class:`PapyrusVersion`.

    The special string ``'latest'`` resolves to the newest downloaded version.
    This function is the canonical way to turn any user-supplied version
    argument into a validated :class:`PapyrusVersion`.

    :param version: version to validate; may be a string or a
        :class:`PapyrusVersion` already
    :param root_folder: directory that contains the Papyrus data tree
        (default: pystow's home directory)
    :raises IOError: if no Papyrus data has been downloaded at all
    :raises ValueError: if *version* is not among the downloaded versions
    """
    downloaded = get_downloaded_versions(root_folder)
    if not downloaded:
        raise OSError('No Papyrus data found locally (did you download it first?)')
    if isinstance(version, str) and version == 'latest':
        # get_downloaded_versions() returns oldest-first: newest is last.
        pv = downloaded[-1]
    else:
        pv = version if isinstance(version, PapyrusVersion) else PapyrusVersion(version=version)
    if pv not in downloaded:
        available = ', '.join(v.version for v in downloaded)
        raise ValueError(
            f'Version {pv.version!r} is not available locally.\n'
            f'Either download it, or use an already downloaded version.\n'
            f'Downloaded versions: [{available}]',
        )
    if not pv.is_latest:
        aliases = PapyrusVersion.aliases
        latest_alias = aliases['alias'].max()
        latest_rev = max(aliases[aliases['alias'] == latest_alias]['revision'], key=int)
        warnings.warn(
            f"Papyrus {pv.version!r} is not the latest release "
            f"(latest: '{latest_alias}.{latest_rev}'). "
            f"Consider upgrading to access the most recent data.",
            FutureWarning,
            stacklevel=2,
        )
    return pv


def papyrus_version_module(pv: PapyrusVersion, root_folder: str | Path | None = None) -> pystow.Module:
    """Return the pystow Module for *pv*'s on-disk folder.

    :param pv: resolved PapyrusVersion
    :param root_folder: folder containing the bioactivity dataset
        (default: pystow's home folder)
    """
    _set_root_folder(root_folder)
    return pystow.module('papyrus', pv.pystow_path_key)


def get_downloaded_papyrus_files(root_folder: str | Path | None = None) -> pd.DataFrame:
    """Return a DataFrame describing which Papyrus files have been downloaded.

    Columns: ``version`` (canonical string), ``short_name``, ``file_name``,
    ``downloaded`` (bool).

    :param root_folder: folder containing the bioactivity dataset
        (default: pystow's home folder)
    """
    downloaded_versions = get_downloaded_versions(root_folder)
    # links.json is keyed by the old-format version strings ('05.4' etc.)
    files_map = get_papyrus_links(offline=True)

    _TRACKED = {
        'papyrus++', '2D_papyrus', '3D_papyrus',
        '2D_structures', '3D_structures',
        '2D_fingerprint', '3D_fingerprint',
        '2D_mordred', '3D_mordred',
        '2D_cddd', '2D_mold2',
        'proteins', 'proteins_unirep', 'proteins_prodec',
    }

    FileInfo = namedtuple('FileInfo', ('version_str', 'pv', 'short_name', 'file_name'))
    file_infos: list[FileInfo] = []
    for pv in downloaded_versions:
        # files_map is keyed by old-format version strings
        version_files = files_map.get(pv.version_old_fmt, {})
        for ftype, fdata in version_files.items():
            if ftype not in _TRACKED:
                continue
            entries = fdata if isinstance(fdata, list) else [fdata]
            for entry in entries:
                file_infos.append(FileInfo(pv.version_old_fmt, pv, ftype, entry['name']))

    rows = []
    for fi in file_infos:
        matches = papyrus_version_module(fi.pv, root_folder=root_folder).base.glob(f'**/{fi.file_name}')
        rows.append({
            'version': fi.pv.version,
            'short_name': fi.short_name,
            'file_name': fi.file_name,
            'downloaded': next(matches, None) is not None,
        },
        )
    return pd.DataFrame(rows)


def locate_file(dirpath: str | Path, regex_pattern: str) -> list[Path]:
    """Return all files in *dirpath* whose names match *regex_pattern*.

    :param dirpath: directory to search (non-recursive)
    :param regex_pattern: regular expression matched against bare filenames
    :raises NotADirectoryError: if *dirpath* does not exist
    :raises FileNotFoundError: if no matching file is found
    """
    dirpath = Path(dirpath)
    if not dirpath.is_dir():
        raise NotADirectoryError(f'Directory does not exist: {dirpath}')
    matches = [
        entry
        for entry in dirpath.iterdir()
        if re.search(regex_pattern, entry.name) and not entry.name.endswith(':ZoneIdentifier')
    ]
    if not matches:
        raise FileNotFoundError(f'No file matching {regex_pattern!r} found in {dirpath}')
    return matches


def _prefer_parquet(files: list[Path]) -> Path:
    """Return the ``.parquet`` file among *files* if one is present, else the first match."""
    for f in files:
        if f.suffix == '.parquet':
            return f
    return files[0]


def get_num_rows_in_file(
        filetype: str,
        is3D: bool,
        descriptor_name: str | None = None,
        version: str | PapyrusVersion = 'latest',
        plusplus: bool = True,
        root_folder: str | Path | None = None,
) -> int:
    """Return the number of data rows in a Papyrus file.

    :param filetype: one of ``'bioactivities'``, ``'structures'``,
        ``'descriptors'``
    :param is3D: whether to consider the stereochemistry-aware (3D) variant
    :param descriptor_name: required when *filetype* is ``'descriptors'``; one
        of ``'cddd'``, ``'mold2'``, ``'mordred'``, ``'fingerprint'``
    :param version: Papyrus version to query
    :param plusplus: when *filetype* is ``'bioactivities'``, use the
        high-quality Papyrus++ subset
    :param root_folder: folder containing the bioactivity dataset
        (default: pystow's home folder)
    :raises ValueError: on invalid *filetype* or *descriptor_name*
    """
    if filetype not in ('bioactivities', 'structures', 'descriptors'):
        raise ValueError(
            "filetype must be one of ['bioactivities', 'structures', 'descriptors']",
        )
    if filetype == 'descriptors' and descriptor_name not in ('cddd', 'mold2', 'mordred', 'fingerprint'):
        raise ValueError(
            "descriptor_name must be one of ['cddd', 'mold2', 'mordred', 'fingerprint'] "
            "when filetype is 'descriptors'",
        )

    pv = version if isinstance(version, PapyrusVersion) else PapyrusVersion(version=version)

    json_file = papyrus_version_module(pv, root_folder=root_folder).join(name='data_size.json')
    # data_size.json is always written as a JSON object.
    sizes = cast(dict, read_jsonfile(json_file))

    if filetype == 'bioactivities':
        if plusplus:
            if 'papyrus_++' in sizes:
                return sizes['papyrus_++']
            if 'papyrus++' in sizes:
                return sizes['papyrus++']
            raise KeyError(
                "Neither 'papyrus_++' nor 'papyrus++' found in data_size.json",
            )
        return sizes['papyrus_3D'] if is3D else sizes['papyrus_2D']
    if filetype == 'structures':
        return sizes['structures_3D'] if is3D else sizes['structures_2D']
    # filetype == 'descriptors' - descriptor_name was validated above.
    if descriptor_name is None:
        raise RuntimeError("descriptor_name unexpectedly None despite filetype == 'descriptors' validation")
    return {
        'cddd': sizes['cddd'],
        'mold2': sizes['mold2'],
        'fingerprint': sizes['E3FP'] if is3D else sizes['ECFP6'],
        'mordred': sizes['mordred_3D'] if is3D else sizes['mordred_2D'],
    }[descriptor_name]


def convert_xz_to_gz(
        input_file: str | Path,
        output_file: str | Path,
        compression_level: int | None = 9,
        progress: bool = False,
) -> None:
    """Transcode an LZMA-compressed ``.xz`` file to a gzip-compressed file.

    :param input_file: path to the source ``.xz`` file
    :param output_file: path to write the ``.gz`` file
    :param compression_level: gzip compression level (1-9, default 9)
    :param progress: display a progress bar
    """
    if compression_level is None:
        compression_level = 9
    output_file = Path(output_file)
    tmp_file = output_file.with_name(f'{output_file.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.converting')
    for stale in output_file.parent.glob(f'{output_file.name}.*.converting'):
        stale.unlink(missing_ok=True)
    chunksize = 10 * 1_048_576  # 10 MB
    try:
        with (
            lzma.open(input_file, 'rb') as fh,
            gzip.open(tmp_file, 'wb', compresslevel=compression_level) as oh,
        ):
            if progress:
                pbar = tqdm(desc='Determining size', unit='B', unit_scale=True,
                            ncols=notebook_safe_ncols(PBAR_NCOLS))
                widen_indeterminate_notebook_bar(pbar)
                size = fh.seek(0, 2)
                fh.seek(0, 0)
                pbar.set_description('Converting')
                # reset() syncs the widget's max too, unlike plain `pbar.total =`.
                pbar.reset(total=size)
            while True:
                chunk = fh.read(chunksize)
                if not chunk:
                    if progress:
                        pbar.close()
                    break
                written = oh.write(chunk)
                if progress:
                    pbar.update(written)
        tmp_file.replace(output_file)
    finally:
        tmp_file.unlink(missing_ok=True)


#: Map of polars dtypes to nullable pandas dtype names
_POLARS_TO_PANDAS_DTYPE: dict = {
    pl.Utf8: 'string',
    pl.Float32: 'float32',
    pl.Float64: 'float64',
    pl.Int8: 'Int8',
    pl.Int16: 'Int16',
    pl.Int32: 'Int32',
    pl.Int64: 'Int64',
    pl.UInt8: 'UInt8',
    pl.UInt16: 'UInt16',
    pl.UInt32: 'UInt32',
    pl.UInt64: 'UInt64',
    pl.Boolean: 'boolean',
}

#: Nullable-integer dtypes, read as float64 then cast back
_NULLABLE_INT_DTYPES: frozenset = frozenset({
    'Int8', 'Int16', 'Int32', 'Int64', 'UInt8', 'UInt16', 'UInt32', 'UInt64',
})

#: Max cells (rows * columns) per pd.read_csv chunk
_CHUNK_CELL_BUDGET: int = 100_000_000


def _schema_overrides_to_pandas_dtype(schema_overrides: dict | None) -> dict | None:
    """Convert a ``{column: polars_dtype}`` mapping to pandas dtype names."""
    if not schema_overrides:
        return None
    return {
        col: _POLARS_TO_PANDAS_DTYPE.get(dtype, 'string')
        for col, dtype in schema_overrides.items()
    }


def _coerce_object_columns_to_string(chunk: pd.DataFrame) -> None:
    """Cast every ``object``-dtyped column of *chunk* to pandas' nullable ``'string'`` dtype, in place.

    A column pandas couldn't type uniformly (e.g. some rows numeric-looking,
    others not) comes back ``object``, mixing real Python ``int``/``str``
    values - ``pyarrow.Table.from_pandas`` fails outright on that mix.
    ``'string'`` stringifies every value the same way and maps NaN-likes to
    ``pd.NA`` rather than the literal text ``"nan"``.
    """
    for col in chunk.columns[chunk.dtypes == object]:  # noqa: E721 - vectorized pandas dtype comparison, not a type identity check
        chunk[col] = chunk[col].astype('string')


def _downcast_integer_overrides(
        chunk: pd.DataFrame,
        overrides: dict,
        forced_float_cols: set,
) -> str | None:
    """Downcast *chunk*'s int-schema columns in place; return the first holding a fraction."""
    for col, target in overrides.items():
        # A shared schema may name a column one file variant lacks.
        if col not in chunk.columns or target not in _NULLABLE_INT_DTYPES or col in forced_float_cols:
            continue
        non_null = chunk[col].dropna()
        if len(non_null) == 0 or (non_null % 1 == 0).all():
            chunk[col] = chunk[col].astype(target)
        else:
            return col
    return None


def _na_values_by_column(
        header: Sequence[str],
        na_values: list,
        dtype: dict,
) -> list | dict:
    """Return *na_values* per column, so '' is missing in non-text columns only."""
    if '' in na_values:
        return na_values
    non_text = {col for col, target in dtype.items() if target != 'string'}
    if not non_text.intersection(header):
        return na_values
    return {
        col: [*na_values, ''] if col in non_text else list(na_values)
        for col in header
    }


def _first_type_mismatch(established: pa.Schema, candidate: pa.Schema) -> str | None:
    """Return the name of the first field whose type in *candidate* differs from *established*, else None."""
    for field in candidate:
        if established.field(field.name).type != field.type:
            return field.name
    return None


#: Max column count for writing Parquet statistics
_STATISTICS_COLUMN_LIMIT = 64


#: Version prefix of file names, e.g. '05.7_' or '05.7++_'
_FILE_VERSION_PREFIX = re.compile(r'^\d+\.\d+(?P<pp>\+\+)?_')

#: Progress-bar labels of file stems
_FILE_LABELS: dict[str, str] = {
    'combined_set_without_stereochemistry':    '2D_papyrus',
    'combined_set_with_stereochemistry':       '3D_papyrus',
    'combined_2D_set_without_stereochemistry': '2D_structures',
    'combined_3D_set_with_stereochemistry':    '3D_structures',
    'combined_set_protein_targets':            'proteins',
    'combined_2D_moldescs_mold2':              '2D_mold2',
    'combined_2D_moldescs_CDDDs':              '2D_cddd',
    'combined_2D_moldescs_mordred2D':          '2D_mordred',
    'combined_3D_moldescs_mordred3D':          '3D_mordred',
    'combined_2D_moldescs_ECFP6':              '2D_fingerprint',
    'combined_3D_moldescs_E3FP':               '3D_fingerprint',
    # unirep was renamed between releases
    'combined_prot_embeddings_unirep':         'proteins_unirep',
    'combined_protdescs_unirep':               'proteins_unirep',
    'combined_protdescs_ProDEC':               'proteins_prodec',
}


def papyrus_file_label(path: str | Path) -> str:
    """Return a short label of a Papyrus file, for a progress bar.

    :param path: path or name of the file
    :returns: the file type, else the bare file name
    """
    name = Path(path).name
    prefix = _FILE_VERSION_PREFIX.match(name)
    stem = (name[prefix.end():] if prefix else name).split('.')[0]
    if prefix is not None and prefix.group('pp'):
        return 'papyrus++'
    return _FILE_LABELS.get(stem, stem)


def convert_xz_to_parquet(
        input_file: str | Path,
        output_file: str | Path,
        separator: str = '\t',
        schema_overrides: dict | None = None,
        null_values: list | str | None = None,
        default_dtype: Any = None,
        dictionary_columns: Sequence[str] | None = None,
        progress: bool = False,
        chunksize: int = 250_000,
        desc: str | None = None,
        position: int = 0,
        total: int | None = None,
        leave: bool = True,
        ncols: int = PBAR_NCOLS,
        on_progress: Callable[[int], None] | None = None,
        on_reset: Callable[[], None] | None = None,
) -> None:
    """Losslessly convert an LZMA-compressed CSV/TSV file to Parquet.

    Uses xz_to_parquet, else falls back to pandas.

    :param input_file: path to the source .xz file
    :param output_file: path to write the .parquet file
    :param separator: field separator
    :param schema_overrides: {column: polars_dtype}
    :param default_dtype: dtype of columns absent from *schema_overrides*
    :param dictionary_columns: columns to dictionary-encode
    :param null_values: values to treat as null (default: ['', 'NA'])
    :param progress: display a progress bar while converting
    :param chunksize: rows per chunk (pandas fallback only)
    :param desc: progress bar label
    :param position: tqdm line offset
    :param total: expected row count
    :param leave: keep the finished bar on screen
    :param ncols: bar width in characters
    :param on_progress: called with the number of rows converted since the last call
    :param on_reset: called when the conversion restarts from row 0
    """
    na_values = null_values if null_values is not None else ['', 'NA']
    fallback_kwargs = {
        'separator': separator, 'schema_overrides': schema_overrides,
        'null_values': null_values, 'progress': progress, 'chunksize': chunksize,
        'desc': desc, 'position': position, 'total': total, 'leave': leave,
        'ncols': ncols, 'on_progress': on_progress, 'on_reset': on_reset,
    }
    # xz_to_parquet always reads '' as null
    if _x2p is None or '' not in na_values:
        _convert_xz_to_parquet_pandas(input_file, output_file, **fallback_kwargs)
        return

    input_file, output_file = Path(input_file), Path(output_file)
    if desc is None:
        desc = f'Converting {papyrus_file_label(input_file)}'
    pbar = tqdm(
        desc=desc, unit=' rows', unit_scale=True, position=position,
        total=total, leave=leave, ncols=notebook_safe_ncols(ncols),
    ) if progress else None
    if pbar is not None:
        widen_indeterminate_notebook_bar(pbar)

    # xz_to_parquet reports running totals; on_progress takes deltas
    reported = 0

    def _on_tick(info: dict) -> None:
        nonlocal reported
        rows = info.get('rows') or 0
        delta = rows - reported
        reported = rows
        if delta <= 0:
            return
        if pbar is not None:
            pbar.update(delta)
        if on_progress is not None:
            on_progress(delta)

    try:
        _x2p.convert(
            input_file, output_file,
            columns=schema_overrides or None,
            default_dtype=default_dtype,
            delimiter=separator,
            # '' is always null and rejected here
            null_values=[v for v in na_values if v != ''] or None,
            # The schema spans every release
            missing_columns='ignore',
            # Some releases hold "1.0" in integer columns
            truncate_zero_decimals=True,
            statistics=(
                'chunk'
                if schema_overrides and len(schema_overrides) <= _STATISTICS_COLUMN_LIMIT
                else 'none'
            ),
            # Otherwise xz_to_parquet decides
            **({'dictionary_encoding': list(dictionary_columns)}
               if dictionary_columns else {}),
            progress=_on_tick,
            progress_interval=0.5,
        )
    except (_x2p.SchemaError, _x2p.CsvParseError):
        # Let pandas infer or widen the dtype
        if pbar is not None:
            pbar.close()
            pbar = None
        _convert_xz_to_parquet_pandas(input_file, output_file, **fallback_kwargs)
        return
    finally:
        if pbar is not None:
            pbar.close()


def _convert_xz_to_parquet_pandas(
        input_file: str | Path,
        output_file: str | Path,
        separator: str = '\t',
        schema_overrides: dict | None = None,
        null_values: list | str | None = None,
        progress: bool = False,
        chunksize: int = 250_000,
        desc: str | None = None,
        position: int = 0,
        total: int | None = None,
        leave: bool = True,
        ncols: int = PBAR_NCOLS,
        on_progress: Callable[[int], None] | None = None,
        on_reset: Callable[[], None] | None = None,
) -> None:
    """Pandas fallback of convert_xz_to_parquet."""
    input_file = Path(input_file)
    output_file = Path(output_file)
    # Unique temporary file, renamed once complete
    tmp_parquet = output_file.with_name(f'{output_file.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.converting')
    for stale in output_file.parent.glob(f'{output_file.name}.*.converting'):
        stale.unlink(missing_ok=True)
    na_values = null_values if null_values is not None else ['', 'NA']
    overrides = _schema_overrides_to_pandas_dtype(schema_overrides) or {}
    # Only ever narrow chunksize (never raise it) to fit _CHUNK_CELL_BUDGET.
    if overrides:
        chunksize = min(chunksize, max(1000, _CHUNK_CELL_BUDGET // len(overrides)))
    forced_string_cols: set[str] = set()
    forced_float_cols: set[str] = set()
    # Header for per-column na_values
    header: list[str] = (
        pd.read_csv(input_file, sep=separator, compression='xz', nrows=0).columns.tolist()
        if '' not in na_values and any(target != 'string' for target in overrides.values())
        else []
    )
    if desc is None:
        desc = f'Converting {papyrus_file_label(input_file)}'

    pbar = tqdm(
        desc=desc, unit=' rows', unit_scale=True, position=position,
        total=total, leave=leave, ncols=notebook_safe_ncols(ncols),
    ) if progress else None
    if pbar is not None:
        widen_indeterminate_notebook_bar(pbar)
    try:
        while True:
            # Integer columns are read as float64 and cast back later
            dtype = {
                col: ('float64' if target in _NULLABLE_INT_DTYPES else target)
                for col, target in overrides.items()
            }
            dtype.update(dict.fromkeys(forced_string_cols, 'string'))
            writer = None
            first_schema: pa.Schema | None = None
            drift: tuple[str, str] | None = None
            tmp_parquet.unlink(missing_ok=True)
            if pbar is not None:
                pbar.reset()
            if on_reset is not None:
                on_reset()
            try:
                # Keep quoting: some fields hold embedded newlines.
                # low_memory=False avoids DtypeWarnings breaking the progress bar
                reader = pd.read_csv(
                    input_file, sep=separator, compression='xz', chunksize=chunksize,
                    dtype=dtype, keep_default_na=False, low_memory=False,
                    na_values=(
                        _na_values_by_column(header, na_values, dtype) if header else na_values
                    ),
                )
                for chunk in reader:
                    _coerce_object_columns_to_string(chunk)
                    float_drift_col = _downcast_integer_overrides(chunk, overrides, forced_float_cols)
                    if float_drift_col is not None:
                        drift = (float_drift_col, 'float')
                        break
                    table = pa.Table.from_pandas(chunk, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(tmp_parquet, table.schema)
                        first_schema = table.schema
                    else:
                        mismatch_col = _first_type_mismatch(first_schema, table.schema)
                        if mismatch_col is not None:
                            drift = (mismatch_col, 'string')
                            break
                    writer.write_table(table)
                    if pbar is not None:
                        pbar.update(len(chunk))
                    if on_progress is not None:
                        on_progress(len(chunk))
                if drift is None and writer is None:  # pragma: no cover
                    # Defensive: a header-only input still yields one chunk
                    empty = pd.read_csv(
                        input_file, sep=separator, compression='xz', nrows=0, dtype=dtype,
                    )
                    _coerce_object_columns_to_string(empty)
                    pq.write_table(pa.Table.from_pandas(empty, preserve_index=False), tmp_parquet)
            finally:
                if writer is not None:
                    writer.close()
            if drift is None:
                break
            drifted_col, kind = drift
            (forced_string_cols if kind == 'string' else forced_float_cols).add(drifted_col)
        tmp_parquet.replace(output_file)
    finally:
        if pbar is not None:
            pbar.close()
        tmp_parquet.unlink(missing_ok=True)


#: Matches an SD tag line, e.g. ``> <InChIKey>`` or ``>  <Name> (1)``.
_SD_PROP_PATTERN = re.compile(r'^>.*?<([^>]+)>')

#: SD-record delimiter and the two accepted spellings of the CTAB terminator.
_SD_RECORD_END = '$$$$'
_SD_CTAB_END_MARKERS = ('M  END', 'M END')


def _split_ctab_and_properties(lines: list[str]) -> tuple[str, dict[str, str]]:
    """Split one SD record's lines into its CTAB block and SD tag properties.

    :param lines: lines of a single record, not including the trailing
        ``$$$$`` delimiter
    :returns: ``(ctab, properties)``, mapping each ``> <TAG>`` name to its
        (stripped) value
    """
    end_idx = next(
        (i for i, line in enumerate(lines) if line.startswith(_SD_CTAB_END_MARKERS)),
        None,
    )
    if end_idx is None:
        # No 'M  END': end the CTAB at the first '>' tag, or the whole block.
        end_idx = next((i - 1 for i, line in enumerate(lines) if line.startswith('>')), len(lines) - 1)

    ctab = ''.join(lines[:end_idx + 1])

    properties: dict[str, str] = {}
    current_prop: str | None = None
    current_value: list[str] = []
    for line in lines[end_idx + 1:]:
        if line.startswith('>'):
            if current_prop is not None:
                properties[current_prop] = ''.join(current_value).strip()
            match = _SD_PROP_PATTERN.match(line)
            current_prop = match.group(1) if match else None
            current_value = []
        elif current_prop is not None:
            current_value.append(line)
    if current_prop is not None:
        properties[current_prop] = ''.join(current_value).strip()
    return ctab, properties


def convert_sd_to_parquet(
        input_file: str | Path,
        output_file: str | Path,
        chunksize: int = 20_000,
        progress: bool = False,
        desc: str | None = None,
        position: int = 0,
        total: int | None = None,
        leave: bool = True,
        ncols: int = PBAR_NCOLS,
        on_progress: Callable[[int], None] | None = None,
) -> None:
    """Losslessly convert an LZMA-compressed SD file to a structures Parquet file.

    One row per molecule: SD tags as strings and the raw CTAB in a 'ctab' column.

    :param input_file: path to the source .sd.xz file
    :param output_file: path to write the .parquet file
    :param chunksize: molecules per write batch
    :param progress: display a progress bar while converting
    :param desc: progress bar label
    :param position: tqdm line offset
    :param total: expected molecule count
    :param leave: keep the finished bar visible after this function returns
    :param ncols: fixed bar width in characters
    :param on_progress: called with each chunk's row count (a delta) - lets
        a caller in its own process report progress to the process
        rendering the bar, instead of rendering one here
    """
    input_file = Path(input_file)
    output_file = Path(output_file)
    tmp_parquet = output_file.with_name(f'{output_file.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.converting')
    for stale in output_file.parent.glob(f'{output_file.name}.*.converting'):
        stale.unlink(missing_ok=True)
    if desc is None:
        desc = f'Converting {papyrus_file_label(input_file)}'

    properties: list[str] = []
    seen: set[str] = set()
    with lzma.open(input_file, 'rt') as fh:
        for line in fh:
            if line.startswith('>'):
                match = _SD_PROP_PATTERN.match(line)
                if match:
                    name = match.group(1)
                    if name not in seen:
                        seen.add(name)
                        properties.append(name)

    schema = pa.schema(
        [pa.field(name, pa.string()) for name in properties]
        + [pa.field('ctab', pa.large_binary())],
    )

    def _write_chunk(writer: pq.ParquetWriter, records: list[tuple[str, dict]]) -> None:
        columns: dict[str, list] = {name: [] for name in properties}
        ctabs: list[bytes] = []
        for ctab, props in records:
            for name in properties:
                columns[name].append(props.get(name))
            ctabs.append(ctab.encode('utf-8'))
        arrays = [pa.array(columns[name], type=pa.string()) for name in properties]
        arrays.append(pa.array(ctabs, type=pa.large_binary()))
        writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
        if pbar is not None:
            pbar.update(len(records))
        if on_progress is not None:
            on_progress(len(records))

    pbar = tqdm(
        desc=desc, unit=' mols', unit_scale=True, position=position,
        total=total, leave=leave, ncols=notebook_safe_ncols(ncols),
    ) if progress else None
    if pbar is not None:
        widen_indeterminate_notebook_bar(pbar)
    try:
        with pq.ParquetWriter(tmp_parquet, schema, compression='zstd') as writer:
            with lzma.open(input_file, 'rt') as fh:
                chunk: list[tuple[str, dict]] = []
                record_lines: list[str] = []
                for line in fh:
                    if line.startswith(_SD_RECORD_END):
                        ctab, props = _split_ctab_and_properties(record_lines)
                        record_lines = []
                        if ctab.strip():
                            chunk.append((ctab, props))
                        if len(chunk) == chunksize:
                            _write_chunk(writer, chunk)
                            chunk = []
                    else:
                        record_lines.append(line)
                # A malformed file missing the final '$$$$' still yields its last record.
                if record_lines:
                    ctab, props = _split_ctab_and_properties(record_lines)
                    if ctab.strip():
                        chunk.append((ctab, props))
                if chunk:
                    _write_chunk(writer, chunk)
        tmp_parquet.replace(output_file)
    finally:
        if pbar is not None:
            pbar.close()
        tmp_parquet.unlink(missing_ok=True)


def convert_gz_to_xz(
        input_file: str | Path,
        output_file: str | Path,
        compression_level: int | None = lzma.PRESET_DEFAULT,
        extreme: bool = False,
        progress: bool = False,
) -> None:
    """Transcode a gzip-compressed file to an LZMA-compressed ``.xz`` file.

    :param input_file: path to the source ``.gz`` file
    :param output_file: path to write the ``.xz`` file
    :param compression_level: LZMA compression preset (0-9, default 6)
    :param extreme: apply the LZMA extreme-compression flag
    :param progress: display a progress bar
    """
    if compression_level is None:
        compression_level = lzma.PRESET_DEFAULT
    preset = compression_level | lzma.PRESET_EXTREME if extreme else compression_level
    output_file = Path(output_file)
    tmp_file = output_file.with_name(f'{output_file.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.converting')
    for stale in output_file.parent.glob(f'{output_file.name}.*.converting'):
        stale.unlink(missing_ok=True)
    chunksize = 10 * 1_048_576  # 10 MB
    try:
        with (
            gzip.open(input_file, 'rb') as fh,
            lzma.open(tmp_file, 'wb', preset=preset) as oh,
        ):
            if progress:
                pbar = tqdm(desc='Determining size', unit='B', unit_scale=True,
                            ncols=notebook_safe_ncols(PBAR_NCOLS))
                widen_indeterminate_notebook_bar(pbar)
                size = fh.seek(0, 2)
                fh.seek(0, 0)
                pbar.set_description('Converting')
                # reset() syncs the widget's max too, unlike plain `pbar.total =`.
                pbar.reset(total=size)
            while True:
                chunk = fh.read(chunksize)
                if not chunk:
                    if progress:
                        pbar.close()
                    break
                written = oh.write(chunk)
                if progress:
                    pbar.update(written)
        tmp_file.replace(output_file)
    finally:
        tmp_file.unlink(missing_ok=True)
