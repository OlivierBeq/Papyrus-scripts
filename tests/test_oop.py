# -*- coding: utf-8 -*-

"""End-to-end integration tests for the object-oriented (PapyrusDataset) API.

Runs on slices of real Papyrus data, or on the downloaded releases with PAPYRUS_FULL_DATA=1.
"""

import os
import unittest
from itertools import product

import numpy as np
import polars as pl
import pystow
import pytest
from parameterized import parameterized, parameterized_class
from polars.testing import assert_frame_equal

from src.papyrus_scripts import PapyrusDataset, preprocess, reader
from tests.papyrus_scenarios import SCENARIOS, YEAST, YEAST_PGK
from tests.papyrus_slices import install_slices, remove_new_files_at_exit, revisions, slice_root

pytestmark = pytest.mark.slices

#: Run on the complete releases
FULL_DATA = os.environ.get('PAPYRUS_FULL_DATA') == '1'
# Size of chunks of raw file to read
CHUNKSIZE = int(1e6) if FULL_DATA else 10_000
# Path root directory of raw files (None = pystow's default)
SOURCE_PATH = None if FULL_DATA else slice_root()
#: Activity-type flags of a bioactivity row
_TYPE_COLUMNS = ('type_IC50', 'type_EC50', 'type_KD', 'type_Ki', 'type_other')


def setUpModule():
    if FULL_DATA:
        # Remove files the tests add
        remove_new_files_at_exit(pystow.module('papyrus').base)


def parametrized_test_name_func(testcase_func, _, param):
    return "{}_{}".format(
        testcase_func.__name__,
        parameterized.to_safe_name("_".join(str(x) for x in param.args)),
    )


def parametrized_testclass_name_func(cls, _, params_dict):
    return "{}_{}".format(
        cls.__name__,
        parameterized.to_safe_name("_".join(f'{k}_{v}' for k, v in params_dict.items())),
    )


@parameterized_class(
    ('stereo', 'version', 'plusplus'),
    list(product(
        [True, False],
        revisions(),
        [True, False],
    )), class_name_func=parametrized_testclass_name_func)
class TestPapyrusDataset(unittest.TestCase):
    """One Papyrus version/stereochemistry combination per parametrization."""

    @classmethod
    def setUpClass(cls):
        if not FULL_DATA:
            install_slices(SOURCE_PATH)

    def setUp(self):
        if self.plusplus and self.stereo:
            with self.assertRaises(ValueError):
                self._read_papyrus()
            self.skipTest('Papyrus++ has no stereochemistry (chiral) data')
        if not FULL_DATA:
            return
        try:
            self._read_papyrus()
        except FileNotFoundError as exc:
            self.skipTest(f'Papyrus {self.version} is downloaded without this file: {exc}')
        except ValueError as exc:
            if 'not available locally' not in str(exc):
                raise
            self.skipTest(f'Papyrus {self.version} is not downloaded here')

    def _read_papyrus(self):
        return reader.read_papyrus(is3d=self.stereo, version=self.version, plusplus=self.plusplus,
                                   chunksize=CHUNKSIZE, source_path=SOURCE_PATH)

    def _read_protein_set(self):
        return reader.read_protein_set(version=self.version, source_path=SOURCE_PATH)

    def _new_dataset(self):
        return PapyrusDataset(is3d=self.stereo, version=self.version, plusplus=self.plusplus,
                              chunksize=CHUNKSIZE, source_path=SOURCE_PATH, download_progress=False)

    def assertDataFrameEqual(self, df1: pl.DataFrame, df2: pl.DataFrame):
        # assert_frame_equal alone would also pass for two empty-but-
        # matching-schema frames; require actual data on both sides too.
        self.assertFalse(df1.is_empty())
        self.assertFalse(df2.is_empty())
        assert_frame_equal(df1, df2, check_exact=True)

    def assertEnoughRows(self, df: pl.DataFrame, scenario: str):
        """Fail unless *df* has the minimum rows of *scenario*."""
        minimum = SCENARIOS[scenario].min_rows(self.stereo, self.plusplus)
        self.assertGreaterEqual(df.height, minimum, f'{scenario} needs at least {minimum} rows')

    def _functional(self, scenario: str, with_proteins: bool = True) -> pl.DataFrame:
        """The functional API's result for *scenario*, aggregated."""
        proteins = self._read_protein_set() if with_proteins else None
        filtered = SCENARIOS[scenario].chain(self._read_papyrus(), proteins)
        return preprocess.consume_chunks(filtered, progress=(not self.plusplus))

    def test_medium_quality_kinase(self):
        # 1) Obtain data through the functional API
        fn_data_agg = self._functional('medium_quality_kinase')
        # 2) Obtain data through the object-oriented API
        oop_data_agg = (self._new_dataset()
                        .keep_quality('medium')
                        .keep_protein_class({'l2': 'Kinase'})
                        .aggregate(progress=(not self.plusplus)))
        # 3) Ensure datasets are equal
        self.assertDataFrameEqual(fn_data_agg, oop_data_agg)
        self.assertEnoughRows(oop_data_agg, 'medium_quality_kinase')
        # 4) Test values
        for quality in oop_data_agg['Quality'].unique():
            self.assertIn(quality.lower(), ['high', 'medium'])
        self.assertEqual(
            oop_data_agg['Classification'].str.split('->').list.get(1).unique().to_list(),
            ['Kinase'],
        )

    def test_all_quality_human_adenosine_receptors_ic50(self):
        # 1) Obtain data through the functional API
        fn_data_agg = self._functional('all_quality_human_adenosine_receptors_ic50')
        # 2) Obtain data through the object-oriented API
        oop_data_agg = (self._new_dataset()
                        .keep_organism('Homo sapiens (Human)')
                        .keep_protein_class({'l5': 'Adenosine receptor'})
                        .keep_activity_type('ic50')
                        .aggregate(progress=(not self.plusplus)))
        # 3) Ensure datasets are equal
        self.assertDataFrameEqual(fn_data_agg, oop_data_agg)
        self.assertEnoughRows(oop_data_agg, 'all_quality_human_adenosine_receptors_ic50')
        del fn_data_agg
        # 4) Test values
        self.assertEqual(
            oop_data_agg['Classification'].str.split('->').list.get(4).unique().to_list(),
            ['Adenosine receptor'],
        )
        self.assertEqual(oop_data_agg['type_IC50'].cast(pl.Int64).unique().to_list(), [1])
        oop_data_proteins = (PapyrusDataset.from_dataframe(oop_data_agg, self.stereo, self.version, self.plusplus,
                                                            source_path=SOURCE_PATH)
                             .proteins(progress=True)
                             .to_dataframe(False))
        self.assertEqual(len(oop_data_agg['accession'].unique()), len(oop_data_proteins))
        self.assertEqual(oop_data_proteins['Organism'].unique().to_list(), ['Homo sapiens (Human)'])

    def assertMeasurementTypes(self, df: pl.DataFrame, types: list[str]):
        """Fail unless every measurement of *df* is of one of *types*."""
        allowed = {f'type_{kind}' for kind in types}
        # Older Papyrus++ files have no type_other
        columns = [column for column in _TYPE_COLUMNS if column in df.columns]
        for row in df.select('pchembl_value', *columns).iter_rows(named=True):
            values = row['pchembl_value']
            n = 1 if values is None else len(str(values).split(';'))
            flags = {}
            for column in _TYPE_COLUMNS:
                value = row.get(column)
                fields = ['0'] if value is None or str(value).lower() in ('', 'na', 'nan') else str(value).split(';')
                self.assertIn(len(fields), {1, n}, f'{column} = {value!r} for {n} pchembl values')
                flags[column] = fields * n if len(fields) == 1 else fields
            for i in range(n):
                kinds = {column for column in _TYPE_COLUMNS if float(flags[column][i]) == 1}
                self.assertTrue(kinds and kinds <= allowed,
                                f'measurement {i + 1} of {n} is {sorted(kinds) or "of no type"}, not one of {types}: '
                                f'{ {column: row.get(column) for column in _TYPE_COLUMNS} }')

    def _check_chembl_mouse_cc_chemokine_receptors(self, scenario: str, types: list[str]):
        # 1) Obtain data through the functional API
        fn_data_agg = self._functional(scenario)
        # 2) Obtain data through the object-oriented API
        oop_data_agg = (self._new_dataset()
                        .keep_source('chembl')
                        .keep_organism('Mus musculus (Mouse)')
                        .keep_protein_class({'l5': 'CC chemokine receptor'})
                        .not_isin('accession', ['P13500', 'P13501'])
                        .keep_activity_type([kind.lower() for kind in types])
                        .aggregate(progress=(not self.plusplus)))
        # 3) Ensure datasets are equal
        self.assertDataFrameEqual(fn_data_agg, oop_data_agg)
        self.assertEnoughRows(oop_data_agg, scenario)
        del fn_data_agg
        # 4) Test values
        self.assertEqual(len(oop_data_agg['source'].unique()), 1)
        self.assertTrue(oop_data_agg['source'].unique().item().lower().startswith('chembl'))
        self.assertMeasurementTypes(oop_data_agg, types)
        self.assertEqual(
            oop_data_agg['Classification'].str.split('->').list.get(4).unique().to_list(),
            ['CC chemokine receptor'],
        )
        for accession in oop_data_agg['accession'].unique():
            self.assertNotIn(accession, ['P13500', 'P13501'])
        oop_data_proteins = (PapyrusDataset.from_dataframe(oop_data_agg, self.stereo, self.version, self.plusplus,
                                                            source_path=SOURCE_PATH)
                             .proteins(progress=True)
                             .to_dataframe(False))
        self.assertEqual(oop_data_proteins['Organism'].unique().to_list(), ['Mus musculus (Mouse)'])

    def test_chembl_mouse_cc_chemokine_receptors_ki(self):
        self._check_chembl_mouse_cc_chemokine_receptors('chembl_mouse_cc_chemokine_receptors_ki', ['Ki'])

    def test_chembl_mouse_cc_chemokine_receptors_ki_and_kd(self):
        self._check_chembl_mouse_cc_chemokine_receptors('chembl_mouse_cc_chemokine_receptors_ki_and_kd', ['Ki', 'KD'])

    def test_yeast_phosphoglycerate_kinase_kd(self):
        scenario = 'yeast_phosphoglycerate_kinase_kd'
        if not SCENARIOS[scenario].applies(self.stereo, self.plusplus):
            self.skipTest('yeast phosphoglycerate kinase has few KD rows outside 3D data')
        # 1) Obtain data through the functional API
        fn_data_agg = self._functional(scenario, with_proteins=False)
        # 2) Obtain data through the object-oriented API
        oop_data_agg = (self._new_dataset()
                        .keep_accession(YEAST_PGK)
                        .keep_activity_type('kd')
                        .aggregate(progress=(not self.plusplus)))
        # 3) Ensure datasets are equal
        self.assertDataFrameEqual(fn_data_agg, oop_data_agg)
        self.assertEnoughRows(oop_data_agg, scenario)
        del fn_data_agg
        # 4) Test values
        self.assertEqual(oop_data_agg['accession'].unique().to_list(), [YEAST_PGK])
        self.assertMeasurementTypes(oop_data_agg, ['KD'])
        oop_data_proteins = (PapyrusDataset.from_dataframe(oop_data_agg, self.stereo, self.version, self.plusplus,
                                                            source_path=SOURCE_PATH)
                             .proteins(progress=True)
                             .to_dataframe(False))
        self.assertEqual(oop_data_proteins['Organism'].unique().to_list(), [YEAST])

    def test_sharma_klaeger_christmann_egfr_specific_mutants_no_chirality(self):
        # 1) Obtain data through the functional API
        fn_data_agg = self._functional('sharma_klaeger_christmann_egfr_specific_mutants_no_chirality',
                                       with_proteins=False)
        # 2) Obtain data through the object-oriented API
        oop_data_agg = (self._new_dataset()
                        .keep_accession('P00533')
                        .isin('target_id', ['P00533_L858R', 'P00533_L861Q'])
                        .contains('InChIKey', 'UHFFFAOYSA')
                        .keep_source(['sharma', 'klaeger', 'christmann'])
                        .not_contains('InChIKey', '-O$', regex=True)
                        .aggregate(progress=(not self.plusplus)))
        # 3) Ensure datasets are equal
        self.assertDataFrameEqual(fn_data_agg, oop_data_agg)
        self.assertEnoughRows(oop_data_agg, 'sharma_klaeger_christmann_egfr_specific_mutants_no_chirality')
        del fn_data_agg
        # 4) Test values
        self.assertEqual(oop_data_agg['accession'].unique().item(), 'P00533')
        self.assertEqual(
            np.sort(oop_data_agg['target_id'].unique().to_list()).tolist(),
            ['P00533_L858R', 'P00533_L861Q'],
        )
        self.assertEqual(
            oop_data_agg['InChIKey'].str.split('-').list.get(1).unique().item(),
            'UHFFFAOYSA',
        )
        self.assertNotEqual(
            oop_data_agg['InChIKey'].str.split('-').list.get(2).unique().item(),
            'O',
        )


if __name__ == '__main__':
    unittest.main()
