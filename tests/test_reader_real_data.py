# -*- coding: utf-8 -*-

"""Extensive tests for papyrus_scripts.reader against real Papyrus data.

Reads slices of every revision, or the downloaded files of PAPYRUS_REAL_DATA_VERSION:

    papyrus test-real-data --version 2024.09.2 --download
"""

import os
import unittest

import polars as pl
import pyarrow.parquet as pq
import pytest
from parameterized import parameterized_class

from src.papyrus_scripts import reader
from src.papyrus_scripts.utils import IO
from tests import papyrus_slices

pytestmark = pytest.mark.slices

REAL_VERSION = os.environ.get('PAPYRUS_REAL_DATA_VERSION')
if REAL_VERSION:
    VERSIONS = [REAL_VERSION]
    ROOT = os.environ.get('PAPYRUS_REAL_DATA_ROOT') or None
    SAMPLE_SIZE = int(os.environ.get('PAPYRUS_REAL_DATA_SAMPLE_SIZE', '25'))
else:
    VERSIONS = papyrus_slices.revisions()
    ROOT = papyrus_slices.slice_root()
    SAMPLE_SIZE = papyrus_slices.SAMPLE_SIZE
#: Protein targets asked for by id
PROTEIN_SAMPLE_SIZE = min(SAMPLE_SIZE, papyrus_slices.PROTEIN_SAMPLE_SIZE)


def _first_numeric_column(df: pl.DataFrame, id_col: str) -> str | None:
    for col in df.columns:
        if col != id_col:
            return col
    return None


def setUpModule():
    if REAL_VERSION:
        # Remove files the tests add
        folder = IO.papyrus_version_module(IO.PapyrusVersion(version=REAL_VERSION), root_folder=ROOT).base
        papyrus_slices.remove_new_files_at_exit(folder)


def _per_version(cls):
    """One class per version, named after it."""
    return parameterized_class(
        ('version',), [(version,) for version in VERSIONS],
        class_name_func=lambda base, _, params: f'{base.__name__}_{params["version"].replace(".", "_")}',
    )(cls)


class _RealDataTestCase(unittest.TestCase):
    version: str

    @classmethod
    def setUpClass(cls):
        if not REAL_VERSION:
            papyrus_slices.install_slices(ROOT)

    def _sample_connectivities(self, n: int) -> list[str]:
        bio = reader.read_papyrus(is3d=False, plusplus=True, version=self.version, source_path=ROOT, chunksize=1)
        return bio.select('connectivity').head(n).collect()['connectivity'].unique().to_list()


@_per_version
class TestRealBioactivities(_RealDataTestCase):

    def test_papyruspp_2d(self):
        df = reader.read_papyrus(is3d=False, plusplus=True, version=self.version, source_path=ROOT)
        self.assertGreaterEqual(df.height, SAMPLE_SIZE)
        for col in ('Activity_ID', 'connectivity', 'target_id'):
            self.assertIn(col, df.columns)
        if 'pchembl_value_Mean' in df.columns:
            self.assertEqual(df.schema['pchembl_value_Mean'], pl.Float64)
        if REAL_VERSION and self.version < '2024':
            # data_size.json is wrong for older Papyrus++
            folder = IO.papyrus_version_module(IO.PapyrusVersion(version=self.version), root_folder=ROOT).base
            n_expected = sum(pq.ParquetFile(f).metadata.num_rows for f in folder.glob('*++*.parquet'))
        else:
            n_expected = IO.get_num_rows_in_file(
                'bioactivities', is3D=False, plusplus=True, version=self.version, root_folder=ROOT,
            )
        self.assertEqual(df.height, n_expected)

    def test_full_2d(self):
        try:
            df = reader.read_papyrus(is3d=False, plusplus=False, version=self.version, source_path=ROOT,
                                     chunksize=1)
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'2D (non ++) bioactivities not downloaded: {e}')
        head = df.head(SAMPLE_SIZE).collect()
        self.assertEqual(head.height, SAMPLE_SIZE)

    def test_full_3d(self):
        try:
            df = reader.read_papyrus(is3d=True, plusplus=False, version=self.version, source_path=ROOT,
                                     chunksize=1)
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'3D bioactivities not downloaded: {e}')
        head = df.head(SAMPLE_SIZE).collect()
        self.assertEqual(head.height, SAMPLE_SIZE)
        self.assertIn('InChIKey', head.columns)

    def test_papyruspp_lazy_matches_eager(self):
        eager = reader.read_papyrus(is3d=False, plusplus=True, version=self.version, source_path=ROOT)
        lazy = reader.read_papyrus(is3d=False, plusplus=True, version=self.version, source_path=ROOT,
                                   chunksize=1)
        self.assertIsInstance(lazy, pl.LazyFrame)
        self.assertTrue(lazy.collect().equals(eager))

    def test_3d_plusplus_raises(self):
        with self.assertRaises(ValueError):
            reader.read_papyrus(is3d=True, plusplus=True, version=self.version, source_path=ROOT)


@_per_version
class TestRealProteinSet(_RealDataTestCase):

    def test_read_protein_set(self):
        df = reader.read_protein_set(version=self.version, source_path=ROOT)
        self.assertGreaterEqual(df.height, SAMPLE_SIZE)
        self.assertIn('target_id', df.columns)
        self.assertEqual(df['target_id'].null_count(), 0)


@_per_version
class TestRealMolecularDescriptors(_RealDataTestCase):

    def _bounded(self, desc_type: str, is3d: bool) -> pl.DataFrame:
        lazy = reader.read_molecular_descriptors(
            desc_type=desc_type, is3d=is3d, version=self.version, source_path=ROOT, chunksize=1,
        )
        return lazy.head(SAMPLE_SIZE).collect()

    def _run_or_skip(self, desc_type: str, is3d: bool) -> pl.DataFrame | None:
        try:
            df = self._bounded(desc_type, is3d)
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'{desc_type} ({"3D" if is3d else "2D"}) not downloaded: {e}')
            return None
        self.assertEqual(df.height, SAMPLE_SIZE)
        return df

    def test_mold2(self):
        df = self._run_or_skip('mold2', is3d=False)
        if df is not None:
            self.assertTrue(df.schema['D001'].is_integer())

    def test_cddd(self):
        df = self._run_or_skip('cddd', is3d=False)
        if df is not None:
            self.assertEqual(df.schema['CDDD_1'], pl.Float64)

    def test_mordred_2d(self):
        self._run_or_skip('mordred', is3d=False)

    def test_mordred_3d(self):
        self._run_or_skip('mordred', is3d=True)

    def test_fingerprint_2d_ecfp6(self):
        df = self._run_or_skip('fingerprint', is3d=False)
        if df is not None:
            self.assertTrue(df.schema['ECFP6_1'].is_integer())
            self.assertTrue(set(df['ECFP6_1'].to_list()) <= {0, 1})

    def test_fingerprint_3d_e3fp(self):
        df = self._run_or_skip('fingerprint', is3d=True)
        if df is not None:
            self.assertTrue(df.schema['E3FP_1'].is_integer())
            self.assertTrue(set(df['E3FP_1'].to_list()) <= {0, 1})

    def test_all_2d_join(self):
        sample_ids = self._sample_connectivities(SAMPLE_SIZE)
        try:
            df = reader.read_molecular_descriptors(
                desc_type='all', is3d=False, version=self.version, source_path=ROOT, ids=sample_ids,
            )
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'not enough 2D descriptor types downloaded for an "all" join: {e}')
            return
        # Every molecule has every 2D descriptor
        self.assertEqual(set(df['connectivity']), set(sample_ids))

    def test_ids_filter_actually_filters(self):
        sample_ids = self._sample_connectivities(SAMPLE_SIZE)
        try:
            df = reader.read_molecular_descriptors(
                desc_type='fingerprint', is3d=False, version=self.version, source_path=ROOT,
                ids=sample_ids,
            )
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'2D fingerprint descriptors not downloaded: {e}')
            return
        self.assertEqual(set(df['connectivity']), set(sample_ids))


@_per_version
class TestRealProteinDescriptors(_RealDataTestCase):

    def test_unirep(self):
        try:
            df = reader.read_protein_descriptors(desc_type='unirep', version=self.version, source_path=ROOT)
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'unirep descriptors not downloaded: {e}')
            return
        self.assertGreaterEqual(df.height, SAMPLE_SIZE)
        self.assertIn('target_id', df.columns)
        numeric_col = _first_numeric_column(df, 'target_id')
        if numeric_col is not None:
            self.assertEqual(df.schema[numeric_col], pl.Float64)

    def test_unirep_ids_filter(self):
        try:
            all_proteins = reader.read_protein_set(version=self.version, source_path=ROOT)
            sample_ids = all_proteins['target_id'].head(PROTEIN_SAMPLE_SIZE).to_list()
            df = reader.read_protein_descriptors(
                desc_type='unirep', version=self.version, source_path=ROOT, ids=sample_ids,
            )
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'unirep descriptors not downloaded: {e}')
            return
        # Not every target has UniRep descriptors
        self.assertFalse(df.is_empty())
        self.assertTrue(set(df['target_id']).issubset(set(sample_ids)))

    def test_prodec(self):
        try:
            from prodec import ProteinDescriptors
        except ImportError:
            self.skipTest('prodec not installed')
            return
        proteins = reader.read_protein_set(version=self.version, source_path=ROOT)
        sample = proteins.head(2)
        descriptor = ProteinDescriptors().get_descriptor('BLOSUM')
        # No file involved here, so any failure is a real bug, not missing data - don't skip it.
        df = reader.read_protein_descriptors(
            desc_type=descriptor, version=self.version, source_path=ROOT,
            ids=sample['target_id'].to_list(),
        )
        self.assertGreater(df.height, 0)
        self.assertIn('target_id', df.columns)


@_per_version
class TestRealMolecularStructures(_RealDataTestCase):

    def _first_chunk(self, is3d: bool):
        chunks = reader.read_molecular_structures(
            is3d=is3d, version=self.version, source_path=ROOT, chunksize=SAMPLE_SIZE, verbose=False,
        )
        return next(iter(chunks))

    def test_structures_2d(self):
        try:
            chunk = self._first_chunk(is3d=False)
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'2D structures not downloaded: {e}')
            return
        self.assertEqual(chunk.height, SAMPLE_SIZE)
        self.assertIn('mol', chunk.columns)
        self.assertIn('connectivity', chunk.columns)

    def test_structures_3d(self):
        try:
            chunk = self._first_chunk(is3d=True)
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'3D structures not downloaded: {e}')
            return
        self.assertEqual(chunk.height, SAMPLE_SIZE)
        self.assertIn('InChIKey', chunk.columns)

    def test_structures_ids_filter(self):
        try:
            sample_ids = self._sample_connectivities(5)
            df = reader.read_molecular_structures(
                is3d=False, version=self.version, source_path=ROOT, ids=sample_ids, verbose=False,
            )
        except (FileNotFoundError, NotADirectoryError) as e:
            self.skipTest(f'2D structures not downloaded: {e}')
            return
        self.assertEqual(set(df['connectivity']), set(sample_ids))


if __name__ == '__main__':
    unittest.main()
