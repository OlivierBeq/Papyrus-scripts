# -*- coding: utf-8 -*-

"""Reading functions for the Papyrus dataset."""

import warnings
from collections.abc import Generator
from functools import reduce
from pathlib import Path
from typing import cast

import polars as pl
from prodec import Descriptor, Transform
from tqdm.auto import tqdm

from .utils.IO import (
    PBAR_NCOLS,
    PapyrusVersion,
    _prefer_parquet,
    _set_root_folder,
    convert_xz_to_parquet,
    data_type_section_default,
    load_data_type_schemas,
    locate_file,
    notebook_safe_ncols,
    papyrus_version_module,
    process_data_version,
    read_jsonfile,
    version_file_types,
    widen_indeterminate_notebook_bar,
)
from .utils.mol_reader import MolSupplier


def _data_sizes(source_mod) -> dict:
    """Return a version folder's ``data_size.json`` as a ``{key: row_count}`` dict, or ``{}`` if absent."""
    return cast(dict, read_jsonfile(source_mod.join(name='data_size.json')))


def _scan_tabular(
    filepath: Path,
    total: int | None = None,
    keep_original_files: bool = True,
    default_dtype: object | None = None,
    **read_kw,
) -> pl.LazyFrame:
    """Return a lazy scan of a Papyrus tabular file.

    .xz files are converted to Parquet first.

    :param total: expected row count, for the progress bar
    :param keep_original_files: if False, delete the .xz once converted
    :param default_dtype: dtype of columns absent from *schema_overrides*
    """
    if filepath.suffix == '.parquet':
        return pl.scan_parquet(filepath)
    if filepath.suffix == '.xz':
        parquet_path = filepath.with_suffix('.parquet')
        if not parquet_path.is_file():
            convert_xz_to_parquet(
                filepath, parquet_path,
                separator=read_kw.get('separator', '\t'),
                schema_overrides=read_kw.get('schema_overrides'),
                default_dtype=default_dtype,
                null_values=read_kw.get('null_values'),
                progress=True,
                total=total,
            )
        if not keep_original_files:
            filepath.unlink(missing_ok=True)
        return pl.scan_parquet(parquet_path)
    # Keep quoting: some fields hold quoted values with embedded newlines
    return pl.scan_csv(filepath, **read_kw)


#: A single eager DataFrame or a lazy scan (non-greedy).
DataOrChunks = pl.DataFrame | pl.LazyFrame

#: Anything accepted as a ``version`` argument.
VersionArg = str | PapyrusVersion


def _resolve_version(
    version: VersionArg,
    source_path: str | Path | None,
) -> PapyrusVersion:
    """Set pystow home and validate *version* against local data."""
    _set_root_folder(source_path)
    return process_data_version(version=version, root_folder=source_path)


#: {key: (pattern_tmpl, schema_key_tmpl, available 2D/3D variants)}
_MOL_DESC_REGISTRY = {
    'mold2':       (r'\d+\.\d+_combined_{dim}D_moldescs_mold2\.tsv.*',             'mold2',              (False,)),
    'mordred':     (r'\d+\.\d+_combined_{dim}D_moldescs_mordred{dim_int}D\.tsv.*', 'mordred_{dim_int}D', (False, True)),
    'cddd':        (r'\d+\.\d+_combined_{dim}D_moldescs_CDDDs\.tsv.*',             'CDDD',               (False,)),
    'fingerprint': (r'\d+\.\d+_combined_{dim}D_moldescs_{fp}\.tsv.*',              '{fp}',               (False, True)),
}

#: Valid desc_type values of read_molecular_descriptors
MOLECULAR_DESCRIPTOR_TYPES: frozenset[str] = frozenset(_MOL_DESC_REGISTRY) | {'all'}

#: Internal alias
_VALID_DESC_TYPES = MOLECULAR_DESCRIPTOR_TYPES


def validate_molecular_descriptor_type(desc_type: str, is3d: bool | None = None) -> None:
    """Raise unless :func:`read_molecular_descriptors` can read *desc_type*.

    :param desc_type: the value to check
    :param is3d: if given, also check this variant exists
    :raises ValueError: if *desc_type* is invalid
    """
    if desc_type not in MOLECULAR_DESCRIPTOR_TYPES:
        raise ValueError(
            f'desc_type must be one of {sorted(MOLECULAR_DESCRIPTOR_TYPES)}, '
            f'got {desc_type!r}',
        )
    if is3d is None or desc_type == 'all':
        return
    dims = _MOL_DESC_REGISTRY[desc_type][2]
    if is3d not in dims:
        shipped = '3D' if is3d else '2D'
        other   = '2D' if is3d else '3D'
        raise ValueError(
            f'Papyrus ships no {shipped} {desc_type} descriptors, only {other} ones. '
            f"Use is3d={not is3d}, another descriptor, or 'all', which reads "
            f'whichever apply.',
        )


def _resolve_mol_desc_pattern(key: str, is3d: bool):
    pattern_tmpl, schema_key_tmpl, _dims = _MOL_DESC_REGISTRY[key]
    dim     = '3' if is3d else '2'
    dim_int = 3   if is3d else 2
    fp      = 'E3FP' if is3d else 'ECFP6'
    pattern    = pattern_tmpl.format(dim=dim, dim_int=dim_int, fp=fp)
    schema_key = (
        schema_key_tmpl.format(dim=dim, dim_int=dim_int, fp=fp)
        if schema_key_tmpl is not None else None
    )
    return pattern, schema_key


def _read_one_mol_descriptor(
    key: str,
    is3d: bool,
    desc_dir: str | Path,
    schemas: dict,
    sizes: dict,
    lazy: bool,
    ids: list[str] | None,
    id_col: str,
    keep_original_files: bool = True,
) -> DataOrChunks:
    pattern, schema_key = _resolve_mol_desc_pattern(key, is3d)
    files  = locate_file(desc_dir, pattern)
    schema = schemas.get(schema_key) if schema_key is not None else None
    read_kw: dict = dict(separator='\t')
    if schema:
        read_kw['schema_overrides'] = schema
    default_dtype = data_type_section_default(schema_key) if schema_key is not None else None
    picked = _prefer_parquet(files)
    # schema_key doubles as the data_size.json key (see download.py's
    # _SIZE_KEY_BY_FTYPE/_SCHEMA_KEY_BY_FTYPE).
    total = sizes.get(schema_key) if schema_key is not None else None
    data: pl.LazyFrame = _scan_tabular(
        picked, total=total, keep_original_files=keep_original_files,
        default_dtype=default_dtype, **read_kw,
    )
    if ids is not None:
        data = data.filter(pl.col(id_col).is_in(ids))
    return data if lazy else data.collect()


def read_papyrus(
    is3d: bool = False,
    version: VersionArg = 'latest',
    plusplus: bool = True,
    chunksize: int | None = None,
    source_path: str | Path | None = None,
    keep_original_files: bool = True,
) -> DataOrChunks:
    """Read the Papyrus bioactivity dataset.

    :param is3d: load the stereochemistry-aware (3D) variant (default: False)
    :param version: dataset version to read
    :param plusplus: load the high-quality Papyrus++ subset (default: True)
    :param chunksize: when not ``None``, return a lazy :class:`~polars.LazyFrame`
        instead of loading everything into memory; the value itself is ignored.
    :param source_path: root directory for Papyrus data
    :param keep_original_files: keep the ``.tsv.xz`` original after conversion
    :raises ValueError: if the 3D Papyrus++ combination is requested
    """
    if is3d and plusplus:
        raise ValueError('Papyrus++ is only available without stereochemistry.')

    pv         = _resolve_version(version, source_path)
    source_mod = papyrus_version_module(pv, root_folder=source_path)
    schema     = load_data_type_schemas(source_mod).get('papyrus', {})

    stereo_tag = 'with' if is3d else 'without'
    pp_tag     = r'\+\+' if plusplus else ''
    pattern    = rf'\d+\.\d+{pp_tag}_combined_set_{stereo_tag}_stereochemistry\.tsv.*'
    size_key   = 'papyrus_++' if plusplus else ('papyrus_3D' if is3d else 'papyrus_2D')

    filenames = locate_file(source_mod.base, pattern)
    picked    = _prefer_parquet(filenames)
    total     = _data_sizes(source_mod).get(size_key)
    data      = _scan_tabular(
        picked, total=total, keep_original_files=keep_original_files,
        separator='\t', schema_overrides=schema,
        default_dtype=data_type_section_default('papyrus'),
    )
    return data if chunksize is not None else data.collect()


def read_protein_set(
    source_path: str | Path | None = None,
    version: VersionArg = 'latest',
    keep_original_files: bool = True,
) -> pl.DataFrame:
    """Read the protein-target table of the Papyrus dataset.

    :param source_path: root directory for Papyrus data
    :param version: dataset version to read
    :param keep_original_files: keep the ``.tsv.xz`` original after conversion
    """
    pv         = _resolve_version(version, source_path)
    source_mod = papyrus_version_module(pv, root_folder=source_path)

    filenames = locate_file(
        source_mod.base,
        r'\d+\.\d+_combined_set_protein_targets\.tsv.*',
    )
    picked = _prefer_parquet(filenames)
    total  = _data_sizes(source_mod).get('papyrus_proteins')
    # null_values=[] keeps empty strings as empty strings (no implicit NA) -
    # only takes effect on the .xz/.gz fallback path; the Parquet file (when
    # present) was already written with the same null_values by download_papyrus.
    return _scan_tabular(
        picked, total=total, keep_original_files=keep_original_files,
        separator='\t', null_values=[],
    ).collect()


def read_molecular_descriptors(
    desc_type: str = 'mold2',
    is3d: bool = False,
    version: VersionArg = 'latest',
    chunksize: int | None = None,
    source_path: str | Path | None = None,
    ids: list[str] | None = None,
    verbose: bool = True,
    keep_original_files: bool = True,
) -> DataOrChunks:
    """Read pre-computed molecular descriptors.

    :param desc_type: descriptor set; one of ``'mold2'``, ``'mordred'``,
        ``'cddd'``, ``'fingerprint'``, ``'all'``
    :param is3d: load descriptors for the stereochemistry-aware variant
    :param version: dataset version to read
    :param chunksize: when not ``None``, return a lazy :class:`~polars.LazyFrame`
        instead of collecting it (numeric value unused). For ``desc_type='all'``
        the join is always built lazily; this only controls whether it's
        collected (via polars' streaming engine) before returning.
    :param source_path: root directory for Papyrus data
    :param ids: molecule identifiers to retain; ``None`` keeps all.
        Recommended for ``desc_type='all'``: filters each descriptor file
        before the join instead of joining them in full.
    :param verbose: unused; kept for API compatibility
    :param keep_original_files: keep each ``.tsv.xz`` original after conversion
    :raises ValueError: if *desc_type* is not recognised
    """
    # Name only: a missing variant raises FileNotFoundError below
    validate_molecular_descriptor_type(desc_type)

    if desc_type == 'all' and ids is None:
        warnings.warn(
            "read_molecular_descriptors(desc_type='all') without ids= joins "
            'every underlying descriptor file in full - the join is streamed '
            "to keep peak memory bounded, but it still scans and processes "
            'every row of every involved descriptor file. Pass ids= to '
            'filter each descriptor file before the join for a much smaller, '
            'faster read.',
            stacklevel=2,
        )

    pv         = _resolve_version(version, source_path)
    source_mod = papyrus_version_module(pv, root_folder=source_path)
    schemas    = load_data_type_schemas(source_mod)
    sizes      = _data_sizes(source_mod)
    desc_dir   = source_mod.join('descriptors')
    id_col     = 'InChIKey' if is3d else 'connectivity'
    lazy       = chunksize is not None

    if desc_type != 'all':
        return _read_one_mol_descriptor(
            desc_type, is3d, desc_dir, schemas, sizes, lazy, ids, id_col,
            keep_original_files=keep_original_files,
        )

    available = [k for k, (_, _, dims) in _MOL_DESC_REGISTRY.items() if is3d in dims]
    # Always lazy here (independent of `lazy`) so the join is one optimized
    # query with ids= pushed down before it runs.
    frames = [
        _read_one_mol_descriptor(
            k, is3d, desc_dir, schemas, sizes, True, ids, id_col,
            keep_original_files=keep_original_files,
        )
        for k in available
    ]
    joined: pl.LazyFrame = reduce(lambda a, b: a.join(b, on=id_col, how='inner', maintain_order='left'), frames)
    return joined if lazy else joined.collect(engine='streaming')


#: {name: (filename pattern, data_types.json key, links.json file type)}
_PROT_DESC_REGISTRY: dict[str, tuple[str, str, str]] = {
    'unirep': (
        r'(?:\d+\.\d+_combined_prot_embeddings_unirep\.tsv.*)'
        r'|(?:\d+\.\d+_combined_protdescs_unirep\.tsv.*)',
        'unirep', 'proteins_unirep',
    ),
    'prodec': (
        r'\d+\.\d+_combined_protdescs_ProDEC\.tsv.*',
        'prodec', 'proteins_prodec',
    ),
}

#: Valid desc_type names of read_protein_descriptors
PROTEIN_DESCRIPTOR_TYPES: frozenset[str] = frozenset(_PROT_DESC_REGISTRY) | {'custom'}


def _release_ships_protein_descriptor(desc_type: str, version: VersionArg) -> bool:
    """Return whether a release ships *desc_type*'s file (True if unknown)."""
    _pattern, _key, ftype = _PROT_DESC_REGISTRY[desc_type]
    if not isinstance(version, (str, PapyrusVersion)):
        return True
    try:
        shipped = version_file_types(version)
    except ValueError:  # unresolvable version
        return True
    return shipped is None or ftype in shipped


def validate_protein_descriptor_type(
        desc_type: str | Descriptor | Transform,
        version: VersionArg | None = None,
) -> None:
    """Raise unless :func:`read_protein_descriptors` can read *desc_type*.

    :param desc_type: the value to check
    :param version: if given, also check the release ships it
    :raises ValueError: if *desc_type* is invalid
    """
    if isinstance(desc_type, (Descriptor, Transform)):
        return
    if not isinstance(desc_type, str) or desc_type not in PROTEIN_DESCRIPTOR_TYPES:
        raise ValueError(
            f'desc_type must be one of {sorted(PROTEIN_DESCRIPTOR_TYPES)}, or a ProDEC '
            f'Descriptor/Transform, got {desc_type!r}.',
        )
    if (
        version is not None
        and desc_type in _PROT_DESC_REGISTRY
        and not _release_ships_protein_descriptor(desc_type, version)
    ):
        raise ValueError(
            f'Papyrus version {version} ships no {desc_type} protein descriptors. '
            f'Use a version that does, or pass a ProDEC Descriptor/Transform to '
            f'compute descriptors from the sequences instead.',
        )


def read_protein_descriptors(
    desc_type: str | Descriptor | Transform = 'unirep',
    version: VersionArg = 'latest',
    chunksize: int | None = None,
    source_path: str | Path | None = None,
    ids: list[str] | None = None,
    verbose: bool = True,
    keep_original_files: bool = True,
    **kwargs,
) -> pl.DataFrame:
    """Read protein descriptors.

    Precomputed ProDEC descriptors exist from Papyrus 2022.11 on.

    :param desc_type: ``'unirep'``, ``'prodec'``, ``'custom'``, or a ProDEC
        :class:`~prodec.Descriptor` / :class:`~prodec.Transform`
    :param version: dataset version to read (ignored for ``'custom'``)
    :param chunksize: currently has no effect; the returned DataFrame is
        always fully materialised. Kept for API stability.
    :param source_path: for ``'unirep'``/ProDEC: root directory for Papyrus
        data.  For ``'custom'``: path to a TSV file.
    :param ids: target identifiers to retain; ``None`` keeps all
    :param verbose: unused; kept for API compatibility
    :param keep_original_files: keep ``.tsv.xz`` original(s) after conversion;
        ignored for ``desc_type='custom'``
    :param kwargs: extra keyword arguments forwarded to ProDEC ``pandas_get``
    :raises ValueError: if *desc_type* is invalid for the release
    """
    # The release is checked once resolved
    validate_protein_descriptor_type(desc_type)
    if desc_type == 'custom':
        if source_path is None or not Path(source_path).is_file():
            raise ValueError(
                'source_path must point to an existing file when desc_type="custom"',
            )
        return _read_custom_protein_descriptors(source_path, ids)

    if isinstance(desc_type, (Descriptor, Transform)):
        pv           = _resolve_version(version, source_path)
        # read_protein_set expects the pystow-home-equivalent root (matching
        # every other call site in this module) - not a version-specific
        # subdirectory, which get_downloaded_versions can't resolve against.
        # read_protein_set already returns a 'target_id' column - no rename needed.
        protein_data = read_protein_set(
            source_path=source_path, version=pv, keep_original_files=keep_original_files,
        )
        if ids is not None:
            protein_data = protein_data.filter(pl.col('target_id').is_in(ids))
        # Transform exposes is_sequence_valid via its wrapped .Descriptor; a bare Descriptor exposes it directly.
        underlying_descriptor = (
            desc_type.Descriptor if isinstance(desc_type, Transform) else desc_type
        )
        protein_data = protein_data.filter(
            pl.col('Sequence').map_elements(
                underlying_descriptor.is_sequence_valid, return_dtype=pl.Boolean,
            ),
        )
        # ProDEC returns a pandas DataFrame; convert to polars.
        import pandas as _pd
        descriptors: _pd.DataFrame = desc_type.pandas_get(
            protein_data['Sequence'].to_list(),
            protein_data['target_id'].to_list(),
            **kwargs,
        )
        return pl.from_pandas(descriptors.rename(columns={'ID': 'target_id'}))

    if desc_type in _PROT_DESC_REGISTRY:
        pattern, key, _ftype = _PROT_DESC_REGISTRY[desc_type]
        pv         = _resolve_version(version, source_path)
        validate_protein_descriptor_type(desc_type, version=pv)
        source_mod = papyrus_version_module(pv, root_folder=source_path)
        schemas    = load_data_type_schemas(source_mod)
        files      = locate_file(source_mod.join('descriptors'), pattern)
        return _read_protein_descriptor_file(
            _prefer_parquet(files),
            schema=schemas.get(key, {}),
            ids=ids,
            total=_data_sizes(source_mod).get(key),
            keep_original_files=keep_original_files,
            section=key,
        )

    # Unreachable
    raise ValueError(  # pragma: no cover
        f'No reader for protein descriptor type {desc_type!r}',
    )


def read_molecular_structures(
    is3d: bool = False,
    version: VersionArg = 'latest',
    chunksize: int | None = None,
    source_path: str | Path | None = None,
    ids: list[str] | None = None,
    verbose: bool = True,
) -> pl.DataFrame | Generator[pl.DataFrame]:
    """Read molecular structures from the Papyrus SD files.

    Returns a :class:`~polars.DataFrame` (``chunksize=None``) or a generator
    of DataFrames (``chunksize`` set).  The ``'mol'`` column holds RDKit
    :class:`~rdkit.Chem.rdchem.Mol` objects stored as a Polars ``Object``
    series.

    :param is3d: load the stereochemistry-aware (3D) SD file
    :param version: dataset version to read
    :param chunksize: molecules per chunk; ``None`` loads all at once
    :param source_path: root directory for Papyrus data
    :param ids: molecule identifiers to retain; ``None`` keeps all
    :param verbose: show a progress bar
    """
    pv         = _resolve_version(version, source_path)
    source_mod = papyrus_version_module(pv, root_folder=source_path)

    stereo_tag = '' if is3d else 'out'
    dim_tag    = 3  if is3d else 2
    pattern    = rf'\d+\.\d+_combined_{dim_tag}D_set_with{stereo_tag}_stereochemistry\.sd.*'

    sd_files = locate_file(source_mod.join('structures'), pattern)
    sd_file  = _prefer_parquet(sd_files)
    id_col   = 'InChIKey' if is3d else 'connectivity'

    if chunksize is None:
        return _read_structures_full(sd_file, ids, id_col, verbose)
    return _read_structures_chunked(sd_file, chunksize, ids, id_col, verbose)


def molecular_descriptors_available(
    desc_type: str,
    is3d: bool = False,
    version: VersionArg = 'latest',
    source_path: str | Path | None = None,
) -> bool:
    """Return whether every needed descriptor file already exists locally.

    Checks presence only, without reading any of the files that
    :func:`read_molecular_descriptors` would need for *desc_type*.

    :param desc_type: descriptor set; one of ``'mold2'``, ``'mordred'``,
        ``'cddd'``, ``'fingerprint'``, ``'all'``
    :param is3d: check for the stereochemistry-aware variant
    :param version: dataset version to check
    :param source_path: root directory for Papyrus data
    :raises ValueError: if *desc_type* is not recognised
    """
    validate_molecular_descriptor_type(desc_type)

    pv         = _resolve_version(version, source_path)
    source_mod = papyrus_version_module(pv, root_folder=source_path)
    desc_dir   = source_mod.join('descriptors')

    keys = (
        [k for k, (_, _, dims) in _MOL_DESC_REGISTRY.items() if is3d in dims]
        if desc_type == 'all' else [desc_type]
    )
    for key in keys:
        pattern, _ = _resolve_mol_desc_pattern(key, is3d)
        try:
            locate_file(desc_dir, pattern)
        except (FileNotFoundError, NotADirectoryError):
            return False
    return True


def molecular_structures_available(
    is3d: bool = False,
    version: VersionArg = 'latest',
    source_path: str | Path | None = None,
) -> bool:
    """Return whether the needed structures file already exists locally.

    Checks presence only, without reading the file that
    :func:`read_molecular_structures` would need.

    :param is3d: check for the stereochemistry-aware (3D) SD file
    :param version: dataset version to check
    :param source_path: root directory for Papyrus data
    """
    pv         = _resolve_version(version, source_path)
    source_mod = papyrus_version_module(pv, root_folder=source_path)

    stereo_tag = '' if is3d else 'out'
    dim_tag    = 3  if is3d else 2
    pattern    = rf'\d+\.\d+_combined_{dim_tag}D_set_with{stereo_tag}_stereochemistry\.sd.*'

    try:
        locate_file(source_mod.join('structures'), pattern)
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _read_structures_full(
    sd_file: str | Path,
    ids: list[str] | None,
    id_col: str,
    verbose: bool,
) -> pl.DataFrame:
    rows: list = []
    with MolSupplier(sd_file, show_progress=verbose) as supplier:
        for _, mol in supplier:
            props = mol.GetPropsAsDict()
            if ids is not None and props[id_col] not in ids:
                continue
            props['mol'] = mol
            rows.append(props)
    if not rows:
        return pl.DataFrame()
    return pl.from_dicts(rows, schema_overrides={'mol': pl.Object})


def _read_structures_chunked(
    sd_file: str | Path,
    chunksize: int,
    ids: list[str] | None,
    id_col: str,
    verbose: bool,
) -> Generator[pl.DataFrame]:
    if not isinstance(chunksize, int) or chunksize < 1:
        raise ValueError('chunksize must be a positive integer.')

    pbar = tqdm(
        desc='Loading molecular structures', ncols=notebook_safe_ncols(PBAR_NCOLS),
    ) if verbose else None
    if pbar is not None:
        widen_indeterminate_notebook_bar(pbar)
    rows: list = []
    try:
        with MolSupplier(sd_file) as supplier:
            for _, mol in supplier:
                props = mol.GetPropsAsDict()
                if ids is not None and props[id_col] not in ids:
                    continue
                props['mol'] = mol
                rows.append(props)
                if len(rows) == chunksize:
                    if pbar is not None:
                        pbar.update()
                    yield pl.from_dicts(rows, schema_overrides={'mol': pl.Object})
                    rows = []
            if pbar is not None:
                pbar.update()
            if rows:
                yield pl.from_dicts(rows, schema_overrides={'mol': pl.Object})
    finally:
        if pbar is not None:
            pbar.close()


def _read_protein_descriptor_file(
    filepath: str | Path,
    schema: dict,
    ids: list[str] | None,
    total: int | None = None,
    keep_original_files: bool = True,
    section: str = 'unirep',
) -> pl.DataFrame:
    """Read a precomputed protein-descriptor file."""
    df = _scan_tabular(
        Path(filepath), total=total, keep_original_files=keep_original_files,
        separator='\t', schema_overrides=schema,
        default_dtype=data_type_section_default(section),
    ).collect()
    if 'TARGET_NAME' in df.columns:
        df = df.rename({'TARGET_NAME': 'target_id'})
    if ids is not None:
        df = df.filter(pl.col('target_id').is_in(ids))
    return df


def _read_custom_protein_descriptors(
    filepath: str | Path,
    ids: list[str] | None,
) -> pl.DataFrame:
    df = _scan_tabular(Path(filepath), separator='\t').collect()
    if 'TARGET_NAME' in df.columns:
        df = df.rename({'TARGET_NAME': 'target_id'})
    if ids is not None:
        df = df.filter(pl.col('target_id').is_in(ids))
    return df
