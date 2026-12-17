# -*- coding: utf-8 -*-

"""Extensive offline tests for papyrus_scripts.reader.

Runs every reader.py entry point on a small local release, as .xz and as .parquet.
"""

import json
import lzma
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import polars as pl
from prodec import Descriptor, Transform
from rdkit import Chem

from src.papyrus_scripts import reader
from src.papyrus_scripts.utils.IO import convert_sd_to_parquet, convert_xz_to_parquet

#: A real alias+revision from the bundled aliases.json (offline-resolvable),
#: reused only as a folder key inside an isolated tmp pystow home - never
#: touches the real ~/.data directory.
VERSION = '2022.04.2'
#: Numeric-dot-numeric filename prefix matching reader.py's `\d+\.\d+...`
#: patterns; the actual digits are irrelevant to those patterns.
PREFIX = '05.4'

# 2D bioactivity molecules/targets shared across all 2D descriptor fixtures
# so a join (desc_type='all') has overlapping rows to return.
_CONNECTIVITY_IDS = ['CONN1', 'CONN2', 'CONN3']
_INCHIKEY_IDS = ['INCHI1', 'INCHI2']
_TARGET_IDS = ['P1', 'P2']


def _write_xz_tsv(path: Path, df: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(path, 'wb') as fh:
        fh.write(df.write_csv(separator='\t').encode())


def _write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(data, fh)


def _write_sd_xz(path: Path, mols: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plain_path = path.with_suffix('')
    writer = Chem.SDWriter(str(plain_path))
    for mol in mols:
        writer.write(mol)
    writer.close()
    with open(plain_path, 'rb') as fh:
        raw = fh.read()
    plain_path.unlink()
    with lzma.open(path, 'wb') as fh:
        fh.write(raw)


def build_fixture(root: Path) -> None:
    """Populate *root* as a pystow home containing one full Papyrus version.

    :param root: empty directory to use as PYSTOW_HOME-equivalent
        (``source_path``/``root_folder`` argument)
    """
    version_dir = root / 'papyrus' / VERSION
    desc_dir = version_dir / 'descriptors'
    struct_dir = version_dir / 'structures'

    (root / 'papyrus').mkdir(parents=True, exist_ok=True)
    with open(root / 'papyrus' / 'versions.json', 'w') as fh:
        json.dump([VERSION], fh)

    # Bioactivities: 2D, 3D and Papyrus++, with distinct rows per file
    bioactivity_2d = pl.DataFrame({
        'Activity_ID': [f'A{i}' for i in range(1, 6)],
        'connectivity': (_CONNECTIVITY_IDS + _CONNECTIVITY_IDS)[:5],
        'target_id': (_TARGET_IDS * 3)[:5],
        'Quality': ['High', 'Medium', 'Low', 'High', 'Medium'],
        'source': ['chembl'] * 5,
        'pchembl_value_Mean': [6.5, 7.1, 5.0, 8.2, 6.9],
    })
    _write_xz_tsv(
        version_dir / f'{PREFIX}_combined_set_without_stereochemistry.tsv.xz',
        bioactivity_2d,
    )

    bioactivity_pp = pl.DataFrame({
        'Activity_ID': ['P1', 'P2', 'P3'],
        'connectivity': _CONNECTIVITY_IDS,
        'target_id': _TARGET_IDS + [_TARGET_IDS[0]],
        'Quality': ['High', 'High', 'High'],
        'source': ['chembl'] * 3,
        'pchembl_value_Mean': [7.0, 7.5, 8.0],
    })
    _write_xz_tsv(
        version_dir / f'{PREFIX}++_combined_set_without_stereochemistry.tsv.xz',
        bioactivity_pp,
    )

    bioactivity_3d = pl.DataFrame({
        'Activity_ID': ['A1_3D', 'A2_3D', 'A3_3D'],
        'InChIKey': _INCHIKEY_IDS + [_INCHIKEY_IDS[0]],
        'target_id': _TARGET_IDS + [_TARGET_IDS[0]],
        'Quality': ['High', 'Medium', 'High'],
        'source': ['chembl'] * 3,
        'pchembl_value_Mean': [6.0, 6.6, 7.7],
    })
    _write_xz_tsv(
        version_dir / f'{PREFIX}_combined_set_with_stereochemistry.tsv.xz',
        bioactivity_3d,
    )

    # Protein targets
    protein_data = pl.DataFrame({
        'target_id': _TARGET_IDS,
        'UniProtID': ['P1_HUMAN', 'P2_HUMAN'],
        'Organism': ['Homo sapiens (Human)', 'Homo sapiens (Human)'],
        'Sequence': ['MKV', 'MAG'],
    })
    _write_xz_tsv(
        version_dir / f'{PREFIX}_combined_set_protein_targets.tsv.xz',
        protein_data,
    )

    # Molecular descriptors - 2D (keyed by connectivity, same 3 ids
    # everywhere so desc_type='all' can inner-join non-empty results)
    mold2 = pl.DataFrame({
        'connectivity': _CONNECTIVITY_IDS,
        'D001': [1, 2, 3],
        'D002': [4, 5, 6],
    })
    _write_xz_tsv(desc_dir / f'{PREFIX}_combined_2D_moldescs_mold2.tsv.xz', mold2)

    cddd = pl.DataFrame({
        'connectivity': _CONNECTIVITY_IDS,
        'CDDD_1': [0.1, 0.2, 0.3],
        'CDDD_2': [0.4, 0.5, 0.6],
    })
    _write_xz_tsv(desc_dir / f'{PREFIX}_combined_2D_moldescs_CDDDs.tsv.xz', cddd)

    mordred_2d = pl.DataFrame({
        'connectivity': _CONNECTIVITY_IDS,
        'ABC': [1.1, 2.2, 3.3],
    })
    _write_xz_tsv(desc_dir / f'{PREFIX}_combined_2D_moldescs_mordred2D.tsv.xz', mordred_2d)

    ecfp6 = pl.DataFrame({
        'connectivity': _CONNECTIVITY_IDS,
        'ECFP6_1': [0, 1, 1],
        'ECFP6_2': [1, 0, 1],
    })
    _write_xz_tsv(desc_dir / f'{PREFIX}_combined_2D_moldescs_ECFP6.tsv.xz', ecfp6)

    # Molecular descriptors - 3D (keyed by InChIKey)
    mordred_3d = pl.DataFrame({
        'InChIKey': _INCHIKEY_IDS,
        'ABC': [4.4, 5.5],
    })
    _write_xz_tsv(desc_dir / f'{PREFIX}_combined_3D_moldescs_mordred3D.tsv.xz', mordred_3d)

    e3fp = pl.DataFrame({
        'InChIKey': _INCHIKEY_IDS,
        'E3FP_1': [1, 0],
        'E3FP_2': [0, 1],
    })
    _write_xz_tsv(desc_dir / f'{PREFIX}_combined_3D_moldescs_E3FP.tsv.xz', e3fp)

    # Protein descriptors - unirep
    unirep = pl.DataFrame({
        'TARGET_NAME': _TARGET_IDS,
        'UniRep64_AH_1': [0.11, 0.22],
        'UniRep64_AH_2': [0.33, 0.44],
    })
    _write_xz_tsv(desc_dir / f'{PREFIX}_combined_prot_embeddings_unirep.tsv.xz', unirep)

    # Molecular structures - 2D and 3D SD files
    mols_2d = []
    for smi, conn in zip(['CCO', 'c1ccccc1', 'CCN'], _CONNECTIVITY_IDS, strict=True):
        mol = Chem.MolFromSmiles(smi)
        mol.SetProp('connectivity', conn)
        mols_2d.append(mol)
    _write_sd_xz(
        struct_dir / f'{PREFIX}_combined_2D_set_without_stereochemistry.sd.xz', mols_2d,
    )

    mols_3d = []
    for smi, inchikey in zip(['CCO', 'c1ccccc1'], _INCHIKEY_IDS, strict=True):
        mol = Chem.MolFromSmiles(smi)
        mol.SetProp('InChIKey', inchikey)
        mols_3d.append(mol)
    _write_sd_xz(
        struct_dir / f'{PREFIX}_combined_3D_set_with_stereochemistry.sd.xz', mols_3d,
    )

    # data_types.json - real shipped format: plain lowercase type names,
    # not TypeEncoder's __type__-hydrated form.
    _write_json(version_dir / 'data_types.json', {
        'papyrus': {
            'Activity_ID': 'str', 'connectivity': 'str', 'InChIKey': 'str',
            'target_id': 'str', 'Quality': 'str', 'source': 'str',
            'pchembl_value_Mean': 'float',
        },
        'mold2': {'connectivity': 'str', 'D001': 'int', 'D002': 'int'},
        'CDDD': {'connectivity': 'str', 'CDDD_1': 'float', 'CDDD_2': 'float'},
        'mordred_2D': {'connectivity': 'str', 'ABC': 'float'},
        'mordred_3D': {'InChIKey': 'str', 'ABC': 'float'},
        'ECFP6': {'connectivity': 'str', 'ECFP6_1': 'int', 'ECFP6_2': 'int'},
        'E3FP': {'InChIKey': 'str', 'E3FP_1': 'int', 'E3FP_2': 'int'},
        'unirep': {
            'TARGET_NAME': 'str', 'UniRep64_AH_1': 'float', 'UniRep64_AH_2': 'float',
        },
    })

    # data_size.json
    _write_json(version_dir / 'data_size.json', {
        'papyrus_++': 3, 'papyrus_2D': 5, 'papyrus_3D': 3, 'papyrus_proteins': 2,
        'structures_2D': 3, 'structures_3D': 2,
        'mold2': 3, 'CDDD': 3, 'mordred_2D': 3, 'mordred_3D': 2,
        'ECFP6': 3, 'E3FP': 2, 'unirep': 2,
    })


#: A release shipping ProDEC descriptors (added in 2022.11), unlike the fixture above.
_PRODEC_VERSION = '2024.09.2'
_PRODEC_PREFIX = '05.7'


def _build_prodec_fixture(root: Path) -> None:
    """Populate *root* with a release holding only its ProDEC descriptor file.

    :param root: empty directory to use as PYSTOW_HOME-equivalent
    """
    version_dir = root / 'papyrus' / _PRODEC_VERSION
    (root / 'papyrus').mkdir(parents=True, exist_ok=True)
    _write_json(root / 'papyrus' / 'versions.json', [_PRODEC_VERSION])
    _write_xz_tsv(
        version_dir / 'descriptors' / f'{_PRODEC_PREFIX}_combined_protdescs_ProDEC.tsv.xz',
        pl.DataFrame({
            'target_id': _TARGET_IDS,
            'ProDEC_1': [1.5, 2.5],
            'ProDEC_2': [3.5, 4.5],
        }),
    )
    _write_json(version_dir / 'data_types.json', {
        'prodec': {'target_id': 'str', 'ProDEC_1': 'float', 'ProDEC_2': 'float'},
    })
    # No 'prodec' row, as in the real data_size.json.
    _write_json(version_dir / 'data_size.json', {'papyrus_proteins': 2})


def convert_all_tabular_to_parquet(root: Path) -> None:
    """Convert every ``.tsv.xz``/``.sd.xz`` under *root* to ``.parquet``, deleting the original."""
    version_dir = root / 'papyrus' / VERSION
    for xz_path in list(version_dir.rglob('*.tsv.xz')):
        parquet_path = xz_path.with_suffix('.parquet')
        convert_xz_to_parquet(xz_path, parquet_path, separator='\t')
        xz_path.unlink()
    for xz_path in list(version_dir.rglob('*.sd.xz')):
        parquet_path = xz_path.with_suffix('.parquet')
        convert_sd_to_parquet(xz_path, parquet_path)
        xz_path.unlink()


class _ReaderOfflineTests:
    """Mixin with every test_* method; ROOT is set by concrete subclasses."""

    ROOT: str

    def test_read_papyrus_2d_full(self):
        df = reader.read_papyrus(is3d=False, plusplus=False, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['Activity_ID']), ['A1', 'A2', 'A3', 'A4', 'A5'])

    def test_read_papyrus_2d_plusplus_picks_the_right_file(self):
        df = reader.read_papyrus(is3d=False, plusplus=True, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['Activity_ID']), ['P1', 'P2', 'P3'])

    def test_read_papyrus_3d(self):
        df = reader.read_papyrus(is3d=True, plusplus=False, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['Activity_ID']), ['A1_3D', 'A2_3D', 'A3_3D'])

    def test_read_papyrus_3d_plusplus_raises(self):
        with self.assertRaises(ValueError):
            reader.read_papyrus(is3d=True, plusplus=True, version=VERSION, source_path=self.ROOT)

    def test_read_papyrus_lazy_matches_eager(self):
        eager = reader.read_papyrus(is3d=False, plusplus=False, version=VERSION, source_path=self.ROOT)
        lazy = reader.read_papyrus(
            is3d=False, plusplus=False, version=VERSION, source_path=self.ROOT, chunksize=1,
        )
        self.assertIsInstance(lazy, pl.LazyFrame)
        self.assertTrue(lazy.collect().equals(eager))

    def test_read_papyrus_schema_override_applied(self):
        # Regression guard: pchembl_value_Mean must come back as Float64 -
        # not Utf8 - proving data_types.json's plain string type names
        # ("float", not a TypeEncoder __type__ marker) are honored.
        df = reader.read_papyrus(is3d=False, plusplus=False, version=VERSION, source_path=self.ROOT)
        self.assertEqual(df.schema['pchembl_value_Mean'], pl.Float64)

    def test_read_protein_set(self):
        df = reader.read_protein_set(version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['target_id']), _TARGET_IDS)
        self.assertEqual(set(df.columns), {'target_id', 'UniProtID', 'Organism', 'Sequence'})

    def test_molecular_descriptors_mold2(self):
        df = reader.read_molecular_descriptors(desc_type='mold2', is3d=False, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['connectivity']), _CONNECTIVITY_IDS)
        # A file converted elsewhere keeps the dtypes that conversion chose.
        self.assertTrue(df.schema['D001'].is_integer())

    def test_molecular_descriptors_cddd(self):
        df = reader.read_molecular_descriptors(desc_type='cddd', is3d=False, version=VERSION, source_path=self.ROOT)
        self.assertEqual(df.schema['CDDD_1'], pl.Float64)

    def test_molecular_descriptors_mordred_2d(self):
        df = reader.read_molecular_descriptors(desc_type='mordred', is3d=False, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['connectivity']), _CONNECTIVITY_IDS)

    def test_molecular_descriptors_mordred_3d(self):
        df = reader.read_molecular_descriptors(desc_type='mordred', is3d=True, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['InChIKey']), _INCHIKEY_IDS)

    def test_molecular_descriptors_fingerprint_2d_ecfp6(self):
        df = reader.read_molecular_descriptors(
            desc_type='fingerprint', is3d=False, version=VERSION, source_path=self.ROOT,
        )
        # Bits are integers; their width depends on the converter.
        self.assertTrue(df.schema['ECFP6_1'].is_integer())
        self.assertTrue(set(df['ECFP6_1'].to_list()) <= {0, 1})

    def test_molecular_descriptors_fingerprint_3d_e3fp(self):
        df = reader.read_molecular_descriptors(
            desc_type='fingerprint', is3d=True, version=VERSION, source_path=self.ROOT,
        )
        self.assertTrue(df.schema['E3FP_1'].is_integer())
        self.assertTrue(set(df['E3FP_1'].to_list()) <= {0, 1})

    def test_molecular_descriptors_ids_filter(self):
        df = reader.read_molecular_descriptors(
            desc_type='mold2', is3d=False, version=VERSION, source_path=self.ROOT,
            ids=['CONN1'],
        )
        self.assertEqual(df['connectivity'].to_list(), ['CONN1'])

    def test_molecular_descriptors_lazy_matches_eager(self):
        eager = reader.read_molecular_descriptors(desc_type='mold2', is3d=False, version=VERSION, source_path=self.ROOT)
        lazy = reader.read_molecular_descriptors(
            desc_type='mold2', is3d=False, version=VERSION, source_path=self.ROOT, chunksize=1,
        )
        self.assertIsInstance(lazy, pl.LazyFrame)
        self.assertTrue(lazy.collect().equals(eager))

    def test_molecular_descriptors_all_2d(self):
        # Expected: desc_type='all' without ids= warns.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore', message="read_molecular_descriptors\\(desc_type='all'\\).*", category=UserWarning,
            )
            df = reader.read_molecular_descriptors(desc_type='all', is3d=False, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['connectivity']), _CONNECTIVITY_IDS)
        for col in ('D001', 'CDDD_1', 'ABC', 'ECFP6_1'):
            self.assertIn(col, df.columns)

    def test_molecular_descriptors_all_3d(self):
        # Expected: desc_type='all' without ids= warns.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore', message="read_molecular_descriptors\\(desc_type='all'\\).*", category=UserWarning,
            )
            df = reader.read_molecular_descriptors(desc_type='all', is3d=True, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['InChIKey']), _INCHIKEY_IDS)
        for col in ('ABC', 'E3FP_1'):
            self.assertIn(col, df.columns)

    def test_molecular_descriptors_invalid_type_raises(self):
        with self.assertRaises(ValueError):
            reader.read_molecular_descriptors(desc_type='not_a_real_type', version=VERSION, source_path=self.ROOT)

    def test_protein_descriptors_unirep(self):
        df = reader.read_protein_descriptors(desc_type='unirep', version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['target_id']), _TARGET_IDS)
        self.assertNotIn('TARGET_NAME', df.columns)
        self.assertEqual(df.schema['UniRep64_AH_1'], pl.Float64)

    def test_protein_descriptors_unirep_ids_filter(self):
        df = reader.read_protein_descriptors(
            desc_type='unirep', version=VERSION, source_path=self.ROOT, ids=['P1'],
        )
        self.assertEqual(df['target_id'].to_list(), ['P1'])

    def test_protein_descriptors_custom(self):
        with tempfile.TemporaryDirectory() as d:
            custom_path = Path(d) / 'custom.tsv'
            pl.DataFrame({
                'TARGET_NAME': _TARGET_IDS, 'feature': [1, 2],
            }).write_csv(custom_path, separator='\t')
            df = reader.read_protein_descriptors(desc_type='custom', source_path=str(custom_path))
        self.assertIn('target_id', df.columns)
        self.assertEqual(sorted(df['target_id']), _TARGET_IDS)

    def test_protein_descriptors_custom_missing_file_raises(self):
        with self.assertRaises(ValueError):
            reader.read_protein_descriptors(desc_type='custom', source_path='/nonexistent/path.tsv')

    def test_protein_descriptors_invalid_type_raises(self):
        with self.assertRaises(ValueError):
            reader.read_protein_descriptors(desc_type='not_a_real_type', version=VERSION, source_path=self.ROOT)

    def test_protein_descriptors_invalid_type_raises_before_touching_the_data(self):
        # A bad name must be told apart from a missing file.
        with self.assertRaises(ValueError):
            reader.read_protein_descriptors(
                desc_type='not_a_real_type', version=VERSION, source_path='/nonexistent/root',
            )

    def test_validate_protein_descriptor_type_accepts_what_can_be_read(self):
        for desc_type in ('unirep', 'prodec', 'custom',
                          self._mock_prodec_transform(), Mock(spec=Descriptor)):
            with self.subTest(desc_type=desc_type):
                self.assertIsNone(reader.validate_protein_descriptor_type(desc_type))

    def test_validate_protein_descriptor_type_rejects_unknown_names(self):
        for desc_type in ('propdec', 'mold2', '', None, 42):
            with self.subTest(desc_type=desc_type):
                with self.assertRaises(ValueError) as ctx:
                    reader.validate_protein_descriptor_type(desc_type)
                self.assertIn(repr(desc_type), str(ctx.exception))

    def test_validate_protein_descriptor_type_rejects_prodec_for_a_release_without_it(self):
        # ProDEC descriptors were only added in 2022.11.
        with self.assertRaises(ValueError) as ctx:
            reader.validate_protein_descriptor_type('prodec', version='2022.04.2')
        self.assertIn('2022.04.2', str(ctx.exception))
        self.assertIn('prodec', str(ctx.exception))

    def test_validate_protein_descriptor_type_accepts_prodec_for_a_release_with_it(self):
        for version in ('2022.11.1', '2024.09.2'):
            with self.subTest(version=version):
                self.assertIsNone(
                    reader.validate_protein_descriptor_type('prodec', version=version))

    def test_validate_protein_descriptor_type_accepts_unirep_for_every_release(self):
        for version in ('2022.04.2', '2024.09.2'):
            with self.subTest(version=version):
                self.assertIsNone(
                    reader.validate_protein_descriptor_type('unirep', version=version))

    def test_validate_protein_descriptor_type_does_not_judge_an_unknown_release(self):
        # A release missing from the link table is not refused.
        with patch('src.papyrus_scripts.reader.version_file_types', return_value=None):
            self.assertIsNone(
                reader.validate_protein_descriptor_type('prodec', version='2022.04.2'))

    def test_prodec_is_read_from_the_file_papyrus_ships(self):
        # The precomputed file, not the ProDEC library.
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _build_prodec_fixture(root)
            df = reader.read_protein_descriptors(
                desc_type='prodec', version=_PRODEC_VERSION, source_path=str(root),
            )
        self.assertEqual(sorted(df['target_id']), _TARGET_IDS)
        self.assertIn('ProDEC_1', df.columns)
        self.assertEqual(df.schema['ProDEC_1'], pl.Float64)

    def test_prodec_ids_filter(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _build_prodec_fixture(root)
            df = reader.read_protein_descriptors(
                desc_type='prodec', version=_PRODEC_VERSION, source_path=str(root),
                ids=['P1'],
            )
        self.assertEqual(df['target_id'].to_list(), ['P1'])

    def test_prodec_for_a_release_without_it_raises_before_looking_for_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _build_prodec_fixture(root)
            with self.assertRaises(ValueError) as ctx:
                reader.read_protein_descriptors(
                    desc_type='prodec', version=VERSION, source_path=self.ROOT,
                )
        self.assertIn(VERSION, str(ctx.exception))

    def test_protein_descriptors_custom_ids_filter(self):
        with tempfile.TemporaryDirectory() as d:
            custom_path = Path(d) / 'custom.tsv'
            pl.DataFrame({
                'TARGET_NAME': _TARGET_IDS, 'feature': [1, 2],
            }).write_csv(custom_path, separator='\t')
            df = reader.read_protein_descriptors(
                desc_type='custom', source_path=str(custom_path), ids=['P1'],
            )
        self.assertEqual(df['target_id'].to_list(), ['P1'])

    def _mock_prodec_transform(self) -> Transform:
        """Return a mock ProDEC Transform."""
        descriptor = Mock(spec=Descriptor)
        descriptor.is_sequence_valid = Mock(return_value=True)
        transform = Mock(spec=Transform)
        transform.Descriptor = descriptor
        transform.pandas_get = Mock(return_value=pd.DataFrame({
            'ID': _TARGET_IDS, 'PDT_1': [0.1, 0.2],
        }))
        return transform

    def test_protein_descriptors_prodec_transform(self):
        transform = self._mock_prodec_transform()
        df = reader.read_protein_descriptors(desc_type=transform, version=VERSION, source_path=self.ROOT)
        self.assertEqual(sorted(df['target_id']), _TARGET_IDS)
        self.assertIn('PDT_1', df.columns)
        transform.pandas_get.assert_called_once()

    def test_protein_descriptors_prodec_transform_ids_filter(self):
        transform = self._mock_prodec_transform()
        transform.pandas_get = Mock(return_value=pd.DataFrame({'ID': ['P1'], 'PDT_1': [0.1]}))
        reader.read_protein_descriptors(desc_type=transform, version=VERSION, source_path=self.ROOT, ids=['P1'])
        # Only the filtered target's id is passed to pandas_get.
        target_ids_arg = transform.pandas_get.call_args.args[1]
        self.assertEqual(target_ids_arg, ['P1'])

    def test_protein_descriptors_prodec_transform_invalid_sequence_excluded(self):
        transform = self._mock_prodec_transform()
        transform.Descriptor.is_sequence_valid = Mock(side_effect=lambda seq: seq != 'MKV')
        reader.read_protein_descriptors(desc_type=transform, version=VERSION, source_path=self.ROOT)
        sequences_arg = transform.pandas_get.call_args.args[0]
        self.assertNotIn('MKV', sequences_arg)

    def test_molecular_descriptors_available_true(self):
        self.assertTrue(
            reader.molecular_descriptors_available('mold2', is3d=False, version=VERSION, source_path=self.ROOT),
        )

    def test_molecular_descriptors_available_false(self):
        # mold2 is 2D-only - no 3D file exists for it in the fixture.
        self.assertFalse(
            reader.molecular_descriptors_available('mold2', is3d=True, version=VERSION, source_path=self.ROOT),
        )

    def test_molecular_descriptors_available_all_2d(self):
        self.assertTrue(
            reader.molecular_descriptors_available('all', is3d=False, version=VERSION, source_path=self.ROOT),
        )

    def test_molecular_descriptors_available_all_3d(self):
        self.assertTrue(
            reader.molecular_descriptors_available('all', is3d=True, version=VERSION, source_path=self.ROOT),
        )

    def test_molecular_descriptors_available_invalid_type_raises(self):
        with self.assertRaises(ValueError):
            reader.molecular_descriptors_available('not_a_real_type', version=VERSION, source_path=self.ROOT)

    def test_molecular_structures_available_true(self):
        self.assertTrue(
            reader.molecular_structures_available(is3d=False, version=VERSION, source_path=self.ROOT),
        )
        self.assertTrue(
            reader.molecular_structures_available(is3d=True, version=VERSION, source_path=self.ROOT),
        )

    def test_molecular_structures_2d(self):
        df = reader.read_molecular_structures(is3d=False, version=VERSION, source_path=self.ROOT, verbose=False)
        self.assertEqual(len(df), 3)
        self.assertEqual(sorted(df['connectivity']), _CONNECTIVITY_IDS)

    def test_molecular_structures_3d(self):
        df = reader.read_molecular_structures(is3d=True, version=VERSION, source_path=self.ROOT, verbose=False)
        self.assertEqual(len(df), 2)
        self.assertEqual(sorted(df['InChIKey']), _INCHIKEY_IDS)

    def test_molecular_structures_ids_filter(self):
        df = reader.read_molecular_structures(
            is3d=False, version=VERSION, source_path=self.ROOT, verbose=False, ids=['CONN1'],
        )
        self.assertEqual(df['connectivity'].to_list(), ['CONN1'])

    def test_molecular_structures_chunked(self):
        chunks = list(reader.read_molecular_structures(
            is3d=False, version=VERSION, source_path=self.ROOT, chunksize=2, verbose=False,
        ))
        total = sum(len(c) for c in chunks)
        self.assertEqual(total, 3)
        self.assertTrue(all(len(c) <= 2 for c in chunks))

    def test_molecular_structures_chunked_verbose_shows_progress(self):
        # verbose=True exercises the tqdm progress-bar update/close paths.
        chunks = list(reader.read_molecular_structures(
            is3d=False, version=VERSION, source_path=self.ROOT, chunksize=2, verbose=True,
        ))
        self.assertEqual(sum(len(c) for c in chunks), 3)

    def test_molecular_structures_chunked_ids_filter(self):
        chunks = list(reader.read_molecular_structures(
            is3d=False, version=VERSION, source_path=self.ROOT, chunksize=2, verbose=False,
            ids=['CONN1', 'CONN3'],
        ))
        connectivities = sorted(c for chunk in chunks for c in chunk['connectivity'])
        self.assertEqual(connectivities, ['CONN1', 'CONN3'])

    def test_molecular_structures_chunked_invalid_chunksize_raises(self):
        with self.assertRaises(ValueError):
            list(reader.read_molecular_structures(
                is3d=False, version=VERSION, source_path=self.ROOT, chunksize=0, verbose=False,
            ))

    def test_molecular_structures_ids_filter_matching_nothing_is_empty(self):
        df = reader.read_molecular_structures(
            is3d=False, version=VERSION, source_path=self.ROOT, verbose=False, ids=['NOPE'],
        )
        self.assertTrue(df.is_empty())


def _make_root() -> tempfile.TemporaryDirectory:
    tmpdir = tempfile.TemporaryDirectory()
    build_fixture(Path(tmpdir.name))
    return tmpdir


class TestReaderAgainstRawXzFiles(_ReaderOfflineTests, unittest.TestCase):
    """Every test in _ReaderOfflineTests against the raw .tsv.xz/.sd.xz
    layout download_papyrus writes before conversion - exercises reader.py's
    `_open_source` LZMA-decompression fallback path.
    """

    @classmethod
    def setUpClass(cls):
        cls._warnings_ctx = warnings.catch_warnings()
        cls._warnings_ctx.__enter__()
        warnings.filterwarnings('ignore', category=FutureWarning)
        cls._tmpdir = _make_root()
        cls.ROOT = cls._tmpdir.name

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()
        cls._warnings_ctx.__exit__(None, None, None)

    def test_the_project_schema_narrows_the_conversion(self):
        # data_types.json types D001 as UInt8
        df = reader.read_molecular_descriptors(
            desc_type='mold2', is3d=False, version=VERSION, source_path=self.ROOT,
        )
        self.assertEqual(df.schema['D001'], pl.UInt8)


class TestReaderAgainstParquetFiles(_ReaderOfflineTests, unittest.TestCase):
    """Every test in _ReaderOfflineTests against the layout after every file
    has been converted to .parquet and the .xz deleted.
    """

    @classmethod
    def setUpClass(cls):
        cls._warnings_ctx = warnings.catch_warnings()
        cls._warnings_ctx.__enter__()
        warnings.filterwarnings('ignore', category=FutureWarning)
        cls._tmpdir = _make_root()
        cls.ROOT = cls._tmpdir.name
        convert_all_tabular_to_parquet(Path(cls.ROOT))

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()
        cls._warnings_ctx.__exit__(None, None, None)


class TestMolecularStructuresAvailableFalse(unittest.TestCase):
    """A version folder with no structures directory at all - the
    molecular_structures_available() False path the main fixture above
    (which always has both 2D/3D SD files) can't exercise.
    """

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls._tmpdir.name)
        version_dir = root / 'papyrus' / VERSION
        (root / 'papyrus').mkdir(parents=True, exist_ok=True)
        _write_json(root / 'papyrus' / 'versions.json', [VERSION])
        _write_json(version_dir / 'data_types.json', {})
        _write_json(version_dir / 'data_size.json', {})
        cls.ROOT = cls._tmpdir.name

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_molecular_structures_available_false(self):
        self.assertFalse(
            reader.molecular_structures_available(is3d=False, version=VERSION, source_path=self.ROOT),
        )


if __name__ == '__main__':
    unittest.main()
