# -*- coding: utf-8 -*-

"""Lightweight, non-network unit tests for papyrus_scripts.oop.

Unlike tests/test_oop.py (which downloads real Papyrus data end to end),
these tests build a PapyrusDataset directly from a small synthetic
pl.DataFrame via PapyrusDataset._from_data(), to exercise PapyrusDataFilter
without any network access.
"""

import contextlib
import inspect
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import polars as pl
import prodec
from tqdm.auto import tqdm

from src.papyrus_scripts import oop as oop_mod
from src.papyrus_scripts import subsim_search
from src.papyrus_scripts.fingerprint import AtomPairFingerprint, MorganFingerprint
from src.papyrus_scripts.oop import (
    FPSubSim2Engine,
    PapyrusDataset,
    PapyrusDescriptorSet,
    PapyrusMoleculeSet,
    PapyrusPDBProteinSet,
    PapyrusProteinSet,
)
from src.papyrus_scripts.utils import IO


def make_dataset():
    df = pl.DataFrame({
        'Activity_ID': ['A1', 'A2', 'A3'],
        'connectivity': ['C1', 'C2', 'C3'],
        'Quality': ['High', 'Medium', 'Low'],
        'source': ['chembl', 'chembl;other', 'other'],
        'CID': ['1', '2;3', '4'],
        'AID': ['10', '20;30', '40'],
        'type_IC50': ['1', '1;0', '0'],
        'type_EC50': ['0', '0;1', '1'],
        'type_KD': ['0', '0;0', '0'],
        'type_Ki': ['0', '0;0', '0'],
        'type_other': ['0', '0;0', '0'],
        'relation': ['=', '=;=', '='],
        'pchembl_value': ['6.5', '6.5;7.0', '5.0'],
        'Activity_class': [None, None, None],
        'target_id': ['P1', 'P1', 'P2'],
    })
    protein_data = pl.DataFrame({
        'target_id': ['P1', 'P2'],
        'Organism': ['Homo sapiens (Human)', 'Homo sapiens (Human)'],
        'Classification': ['Enzyme->Kinase', 'Enzyme->Protease'],
    })
    papyrus_params = dict(
        is3d=False, version=None, plusplus=True, chunksize=None,
        source_path=None, num_rows=len(df), download_progress=False,
        keep_original_files=False, disk_margin=0.10,
    )
    return PapyrusDataset._from_data(
        papyrus_bioactivity_data=df,
        papyrus_protein_data=protein_data,
        papyrus_params=papyrus_params,
    )


class TestPapyrusDataFilterKeepSourceAndType(unittest.TestCase):
    """Regression test: PapyrusDataFilter.keep_source/keep_activity_type used to
    forward njobs=/verbose= kwargs to preprocess.keep_source/keep_type, which
    have never accepted them, raising TypeError on every call.
    """

    def setUp(self):
        self.dataset = make_dataset()

    def test_keep_source_does_not_raise(self):
        result = self.dataset.keep_source(source='chembl')
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1', 'A2'])

    def test_keep_activity_type_does_not_raise(self):
        result = self.dataset.keep_activity_type(activity_types='ic50')
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1', 'A2'])

    def test_keep_source_via_configured_filter_does_not_raise(self):
        # The class docstring's own documented usage pattern:
        # dataset._filter(njobs=4, progress=True).keep_quality('medium')
        result = self.dataset._filter(njobs=4, progress=True).keep_source(source='chembl')
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1', 'A2'])

    def test_keep_activity_type_via_configured_filter_does_not_raise(self):
        result = self.dataset._filter(njobs=2, progress=True).keep_activity_type(activity_types='ic50')
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1', 'A2'])


class TestPapyrusDataFilterProteinClassAndOrganism(unittest.TestCase):
    """keep_protein_class/keep_organism are generated methods requiring
    protein_data injected from self - previously untested outside the
    network-gated tests/test_oop.py.
    """

    def setUp(self):
        self.dataset = make_dataset()

    def test_keep_protein_class_does_not_raise(self):
        result = self.dataset.keep_protein_class({'l2': 'Kinase'})
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1', 'A2'])

    def test_keep_protein_class_requires_classes(self):
        # keep_protein_class forces `classes` required despite
        # preprocess.keep_protein_class defaulting it to None.
        with self.assertRaises(TypeError):
            self.dataset.keep_protein_class()

    def test_keep_organism_does_not_raise(self):
        result = self.dataset.keep_organism('Homo sapiens (Human)')
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1', 'A2', 'A3'])


class TestPapyrusDataFilterGenericColumn(unittest.TestCase):
    """contains/not_contains/isin/not_isin are generated methods renamed
    from preprocess.keep_contains/keep_not_contains/keep_match/keep_not_match.
    """

    def setUp(self):
        self.dataset = make_dataset()

    def test_contains_does_not_raise(self):
        result = self.dataset.contains('source', 'chembl')
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1', 'A2'])

    def test_not_contains_does_not_raise(self):
        result = self.dataset.not_contains('source', 'chembl')
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A3'])

    def test_isin_does_not_raise(self):
        result = self.dataset.isin('Quality', ['High'])
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A1'])

    def test_not_isin_does_not_raise(self):
        result = self.dataset.not_isin('Quality', ['High'])
        ids = sorted(result.papyrus_bioactivity_data['Activity_ID'])
        self.assertEqual(ids, ['A2', 'A3'])


class TestFPSubSim2EngineFilters(unittest.TestCase):
    """keep_similar_molecules/keep_dissimilar_molecules/keep_substructure_molecules/
    keep_not_substructure_molecules are generated methods with renamed params
    (smiles->molecule_smiles, fp->fingerprint) and injected fpsubsim2_file.
    Mocked at the preprocess.* boundary (real FPSubSim2 search is already
    covered by tests/test_preprocess.py::TestKeepSimilarDissimilarSubstructure);
    FPSubSim2Engine._ensure_loaded is patched to a no-op so no .h5 file or
    network is touched. These tests also verify the generated methods'
    late-binding design: preprocess.<target_name> and MorganFingerprint are
    resolved at call time, so mock.patch here actually takes effect.
    """

    def setUp(self):
        # FPSubSim2Engine.__init__ eagerly constructs a subsim_search.FPSubSim2(),
        # which requires optional deps (tables, FPSim2) not needed for this test.
        self.fpsubsim2_class_patch = patch('src.papyrus_scripts.oop.subsim_search.FPSubSim2')
        self.fpsubsim2_class_patch.start()
        self.addCleanup(self.fpsubsim2_class_patch.stop)

        self.dataset = make_dataset()
        self.ensure_loaded_patch = patch(
            'src.papyrus_scripts.oop.FPSubSim2Engine._ensure_loaded', return_value=None,
        )
        self.ensure_loaded_patch.start()
        self.addCleanup(self.ensure_loaded_patch.stop)

    def test_keep_similar_molecules_delegates_correctly(self):
        called = {}

        def fake_keep_similar(**kwargs):
            called.update(kwargs)
            return self.dataset.papyrus_bioactivity_data

        with patch('src.papyrus_scripts.oop.preprocess.keep_similar', side_effect=fake_keep_similar):
            result = self.dataset.keep_similar_molecules(smiles='CCO', threshold=0.5)

        self.assertEqual(called['molecule_smiles'], 'CCO')
        self.assertEqual(called['threshold'], 0.5)
        self.assertIsInstance(called['fingerprint'], MorganFingerprint)
        self.assertIsInstance(result, PapyrusDataset)

    def test_keep_dissimilar_molecules_delegates_correctly(self):
        called = {}

        def fake_keep_dissimilar(**kwargs):
            called.update(kwargs)
            return self.dataset.papyrus_bioactivity_data

        with patch('src.papyrus_scripts.oop.preprocess.keep_dissimilar', side_effect=fake_keep_dissimilar):
            result = self.dataset.keep_dissimilar_molecules(smiles='CCO', threshold=0.9)

        self.assertEqual(called['molecule_smiles'], 'CCO')
        self.assertEqual(called['threshold'], 0.9)
        self.assertIsInstance(called['fingerprint'], MorganFingerprint)
        self.assertIsInstance(result, PapyrusDataset)

    def test_keep_substructure_molecules_delegates_correctly(self):
        called = {}

        def fake_keep_substructure(**kwargs):
            called.update(kwargs)
            return self.dataset.papyrus_bioactivity_data

        with patch('src.papyrus_scripts.oop.preprocess.keep_substructure', side_effect=fake_keep_substructure):
            result = self.dataset.keep_substructure_molecules(smiles='CCO')

        self.assertEqual(called['molecule_smiles'], 'CCO')
        self.assertNotIn('fingerprint', called)
        self.assertIsInstance(result, PapyrusDataset)

    def test_keep_not_substructure_molecules_delegates_correctly(self):
        called = {}

        def fake_keep_not_substructure(**kwargs):
            called.update(kwargs)
            return self.dataset.papyrus_bioactivity_data

        with patch('src.papyrus_scripts.oop.preprocess.keep_not_substructure', side_effect=fake_keep_not_substructure):
            result = self.dataset.keep_not_substructure_molecules(smiles='CCO')

        self.assertEqual(called['molecule_smiles'], 'CCO')
        self.assertIsInstance(result, PapyrusDataset)


class TestPapyrusDatasetDownloadProgressDefaultsToTrue(unittest.TestCase):
    """download_progress now defaults to True (previously False) on both
    PapyrusDataset.__init__ and PapyrusDataset.from_dataframe, so a bare
    call showing no explicit download_progress= now shows progress bars
    instead of silently downloading with none.
    """

    def test_init_defaults_to_true(self):
        default = inspect.signature(PapyrusDataset.__init__).parameters['download_progress'].default
        self.assertIs(default, True)

    def test_from_dataframe_defaults_to_true(self):
        default = inspect.signature(PapyrusDataset.from_dataframe).parameters['download_progress'].default
        self.assertIs(default, True)

    def test_constructing_without_the_argument_forwards_progress_true(self):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', side_effect=[KeyError(), 0]),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            # No download_progress= passed here - relies on the default.
            PapyrusDataset(version='2022.04.2').aggregate()
        self.assertTrue(mock_download.call_args.kwargs['progress'])


class TestPapyrusDatasetDownloadUsesConsistentFolderKey(unittest.TestCase):
    """Regression test: PapyrusDataset.__init__'s auto-download branch used
    to pass pv.version (the canonical new-format string, e.g. '2022.04.2')
    to download_papyrus, while every read afterwards (get_num_rows_in_file,
    read_papyrus, read_protein_set) used the original pv object directly -
    whose pystow_path_key is the *old*-format string (e.g. '05.4') when the
    caller supplied an old-format version. download_papyrus would then
    resolve its own PapyrusVersion from the canonical string and write to a
    different folder ('2022.04.2') than every read looked under ('05.4'),
    surfacing as a KeyError from a missing data_size.json after a
    multi-gigabyte download had already completed. Fixed by passing
    pv.pystow_path_key everywhere instead, so the write and every read agree.
    """

    def _run_init(self, version):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            # Raise on the first call (cache miss - triggers the download
            # fallback), succeed on the retry after that download.
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', side_effect=[KeyError(), 0]),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            # Construction alone must not download anything - only
            # aggregate() (here, forcing resolution) does.
            PapyrusDataset(version=version, download_progress=False).aggregate()
        return mock_download

    def test_old_format_version_downloads_under_old_format_folder_key(self):
        mock_download = self._run_init('05.4')
        self.assertEqual(mock_download.call_args.kwargs['version'], '05.4')

    def test_new_format_version_downloads_under_new_format_folder_key(self):
        mock_download = self._run_init('2022.04.2')
        self.assertEqual(mock_download.call_args.kwargs['version'], '2022.04.2')


class TestPapyrusDatasetInitDownloadsOnlyTheMinimum(unittest.TestCase):
    """PapyrusDataset.__init__ used to auto-download everything (both
    stereo variants, structures, every descriptor type) regardless of the
    (is3d, plusplus) actually requested. It must now request only the
    matching bioactivity file (plus the always-needed protein-target file,
    itself unconditionally included by download_papyrus) - not structures,
    not descriptors, not the other stereo/++ combination.
    """

    def _run_init(self, **kwargs):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', side_effect=[KeyError(), 0]),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            # Construction alone must not download anything - only
            # aggregate() (here, forcing resolution) does.
            PapyrusDataset(version='2022.04.2', download_progress=False, **kwargs).aggregate()
        return mock_download

    def test_construction_alone_downloads_nothing(self):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file') as mock_num_rows,
            patch('src.papyrus_scripts.oop.reader.read_papyrus') as mock_read_papyrus,
            patch('src.papyrus_scripts.oop.reader.read_protein_set') as mock_read_proteins,
        ):
            PapyrusDataset(version='2022.04.2', download_progress=False)
        mock_download.assert_not_called()
        mock_num_rows.assert_not_called()
        mock_read_papyrus.assert_not_called()
        mock_read_proteins.assert_not_called()

    def test_2d_plusplus_requests_only_matching_bioactivities(self):
        mock_download = self._run_init(is3d=False, plusplus=True)
        call = mock_download.call_args.kwargs
        self.assertEqual(call['nostereo'], True)
        self.assertEqual(call['stereo'], False)
        self.assertEqual(call['only_pp'], True)
        self.assertEqual(call['structures'], False)
        self.assertIsNone(call['descriptors'])

    def test_2d_full_requests_only_matching_bioactivities(self):
        mock_download = self._run_init(is3d=False, plusplus=False)
        call = mock_download.call_args.kwargs
        self.assertEqual(call['nostereo'], True)
        self.assertEqual(call['stereo'], False)
        self.assertEqual(call['only_pp'], False)
        self.assertEqual(call['structures'], False)
        self.assertIsNone(call['descriptors'])

    def test_3d_requests_only_matching_bioactivities(self):
        mock_download = self._run_init(is3d=True, plusplus=False)
        call = mock_download.call_args.kwargs
        self.assertEqual(call['nostereo'], False)
        self.assertEqual(call['stereo'], True)
        self.assertEqual(call['structures'], False)
        self.assertIsNone(call['descriptors'])

    def test_no_download_at_all_on_a_full_cache_hit(self):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=0),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            PapyrusDataset(version='2022.04.2', download_progress=False).aggregate()
        mock_download.assert_not_called()


class TestPapyrusDatasetKeepOriginalFiles(unittest.TestCase):
    """PapyrusDataset(..., keep_original_files=...) must be forwarded as
    download_papyrus's keep_xz, both for the initial auto-download and for
    any descriptor file downloaded lazily afterwards - otherwise there is no
    way for an OOP-API caller to keep the .tsv.xz originals that
    download_papyrus converts to Parquet (and deletes) by default.
    """

    def _run_init(self, **kwargs):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            # Raise on the first call (cache miss - triggers the download
            # fallback), succeed on the retry after that download.
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', side_effect=[KeyError(), 0]),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            dataset = PapyrusDataset(version='2022.04.2', download_progress=False, **kwargs)
            # Construction alone must not download anything - only
            # aggregate() (here, forcing resolution) does.
            dataset.aggregate()
        return dataset, mock_download

    def test_defaults_to_deleting_originals(self):
        _, mock_download = self._run_init()
        self.assertEqual(mock_download.call_args.kwargs['keep_xz'], False)

    def test_keep_original_files_forwarded_as_keep_xz(self):
        _, mock_download = self._run_init(keep_original_files=True)
        self.assertEqual(mock_download.call_args.kwargs['keep_xz'], True)

    def test_descriptor_fallback_download_forwards_keep_original_files(self):
        dataset, _ = self._run_init(keep_original_files=True)
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_descriptors',
                side_effect=[FileNotFoundError, pl.DataFrame()],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch.object(PapyrusDataset, 'aggregate', return_value=pl.DataFrame({'connectivity': []})),
        ):
            descriptor_set = dataset.molecular_descriptors('mold2')
            mock_download.assert_not_called()  # not until aggregate() is called
            descriptor_set.aggregate()
        self.assertEqual(mock_download.call_args.kwargs['keep_xz'], True)

    def test_structures_fallback_forwards_keep_original_files(self):
        dataset, _ = self._run_init(keep_original_files=True)
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_structures',
                side_effect=[FileNotFoundError, pl.DataFrame({'connectivity': [], 'mol': []})],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=0),
            patch.object(PapyrusDataset, 'aggregate', return_value=pl.DataFrame({'connectivity': []})),
        ):
            dataset.molecules().aggregate()
        self.assertEqual(mock_download.call_args.kwargs['keep_xz'], True)

    def test_protein_descriptor_fallback_forwards_keep_original_files(self):
        fake_version = MagicMock()
        fake_version.pystow_path_key = '2022.04.2'
        papyrus_params = dict(
            is3d=False, version=fake_version, plusplus=True, chunksize=None,
            source_path=None, download_progress=False,
            keep_original_files=True, disk_margin=0.10,
        )
        proteins = pl.DataFrame({'target_id': ['P1', 'P2']})
        protein_set = PapyrusProteinSet(proteins, papyrus_params, num_proteins=2)
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_protein_descriptors',
                side_effect=[FileNotFoundError, pl.DataFrame()],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            protein_set.protein_descriptors('unirep')
        self.assertEqual(mock_download.call_args.kwargs['keep_xz'], True)

    def test_fpsubsim2_fallback_forwards_keep_original_files(self):
        with patch('src.papyrus_scripts.oop.subsim_search.FPSubSim2'):
            dataset = make_dataset()
            dataset.papyrus_params['version'] = IO.PapyrusVersion('2022.04.2')
            dataset.papyrus_params['keep_original_files'] = True
            engine = dataset._fpsubsim2
            engine.path = '/nonexistent_xyz/file.h5'
            with (
                # Missing structures are downloaded before the build.
                patch('src.papyrus_scripts.oop.reader.molecular_structures_available',
                      return_value=False),
                patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            ):
                engine._ensure_loaded()
            self.assertEqual(mock_download.call_args.kwargs['keep_xz'], True)


class TestPapyrusDatasetDiskMargin(unittest.TestCase):
    """disk_margin must reach every download_papyrus() call the object API
    can trigger.
    """

    def _run_init(self, **kwargs):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            # Raise on the first call (cache miss - triggers the download
            # fallback), succeed on the retry after that download.
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', side_effect=[KeyError(), 0]),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            dataset = PapyrusDataset(version='2022.04.2', download_progress=False, **kwargs)
            dataset.aggregate()
        return dataset, mock_download

    def test_defaults_to_ten_percent(self):
        _, mock_download = self._run_init()
        self.assertEqual(mock_download.call_args.kwargs['disk_margin'], 0.10)

    def test_custom_value_forwarded_on_initial_download(self):
        _, mock_download = self._run_init(disk_margin=0.25)
        self.assertEqual(mock_download.call_args.kwargs['disk_margin'], 0.25)

    def test_from_dataframe_stores_disk_margin(self):
        with patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()):
            dataset = PapyrusDataset.from_dataframe(
                df=pl.DataFrame({'connectivity': []}), is3d=False, version='2022.04.2',
                disk_margin=0.25,
            )
        self.assertEqual(dataset.papyrus_params['disk_margin'], 0.25)

    def test_structures_fallback_forwards_disk_margin(self):
        dataset, _ = self._run_init(disk_margin=0.25)
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_structures',
                side_effect=[FileNotFoundError, pl.DataFrame({'connectivity': [], 'mol': []})],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=0),
            patch.object(PapyrusDataset, 'aggregate', return_value=pl.DataFrame({'connectivity': []})),
        ):
            dataset.molecules().aggregate()
        self.assertEqual(mock_download.call_args.kwargs['disk_margin'], 0.25)

    def test_descriptor_fallback_forwards_disk_margin(self):
        dataset, _ = self._run_init(disk_margin=0.25)
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_descriptors',
                side_effect=[FileNotFoundError, pl.DataFrame()],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch.object(PapyrusDataset, 'aggregate', return_value=pl.DataFrame({'connectivity': []})),
        ):
            dataset.molecular_descriptors('mold2').aggregate()
        self.assertEqual(mock_download.call_args.kwargs['disk_margin'], 0.25)

    def test_protein_descriptor_fallback_forwards_disk_margin(self):
        fake_version = MagicMock()
        fake_version.pystow_path_key = '2022.04.2'
        papyrus_params = dict(
            is3d=False, version=fake_version, plusplus=True, chunksize=None,
            source_path=None, download_progress=False,
            keep_original_files=False, disk_margin=0.25,
        )
        proteins = pl.DataFrame({'target_id': ['P1', 'P2']})
        protein_set = PapyrusProteinSet(proteins, papyrus_params, num_proteins=2)
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_protein_descriptors',
                side_effect=[FileNotFoundError, pl.DataFrame()],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            protein_set.protein_descriptors('unirep')
        self.assertEqual(mock_download.call_args.kwargs['disk_margin'], 0.25)


class TestFromDataframeMissingProteinData(unittest.TestCase):
    """from_dataframe must raise on missing protein data unless download_if_missing=True."""

    def _df(self):
        return pl.DataFrame({'connectivity': []})

    def test_raises_by_default_on_missing_data(self):
        with patch('src.papyrus_scripts.oop.reader.read_protein_set', side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                PapyrusDataset.from_dataframe(df=self._df(), is3d=False, version='2022.04.2')

    def test_does_not_download_by_default(self):
        with (
            patch('src.papyrus_scripts.oop.reader.read_protein_set', side_effect=FileNotFoundError),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            with self.assertRaises(FileNotFoundError):
                PapyrusDataset.from_dataframe(df=self._df(), is3d=False, version='2022.04.2')
        mock_download.assert_not_called()

    def test_download_if_missing_downloads_and_retries(self):
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_protein_set',
                side_effect=[FileNotFoundError, pl.DataFrame()],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            dataset = PapyrusDataset.from_dataframe(
                df=self._df(), is3d=False, version='2022.04.2', download_if_missing=True,
            )
        mock_download.assert_called_once()
        self.assertIsInstance(dataset.papyrus_protein_data, pl.DataFrame)

    def test_download_if_missing_uses_pystow_path_key_and_forwards_params(self):
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_protein_set',
                side_effect=[FileNotFoundError, pl.DataFrame()],
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            PapyrusDataset.from_dataframe(
                df=self._df(), is3d=True, version='2022.04.2', plusplus=False,
                source_path='/tmp/somewhere', download_progress=False,  # noqa: S108
                keep_original_files=True, disk_margin=0.25, download_if_missing=True,
            )
        kwargs = mock_download.call_args.kwargs
        self.assertEqual(kwargs['version'], '2022.04.2')
        self.assertEqual(kwargs['outdir'], '/tmp/somewhere')  # noqa: S108
        self.assertTrue(kwargs['stereo'])
        self.assertFalse(kwargs['nostereo'])
        self.assertFalse(kwargs['only_pp'])
        self.assertFalse(kwargs['structures'])
        self.assertIsNone(kwargs['descriptors'])
        self.assertFalse(kwargs['progress'])
        self.assertTrue(kwargs['keep_xz'])
        self.assertEqual(kwargs['disk_margin'], 0.25)

    def test_does_not_download_when_data_is_present(self):
        with (
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            PapyrusDataset.from_dataframe(
                df=self._df(), is3d=False, version='2022.04.2', download_if_missing=True,
            )
        mock_download.assert_not_called()


class TestProteinDescriptorsCustomPath(unittest.TestCase):
    """protein_descriptors('custom', ...) must accept a custom_descriptor_path
    and forward it as source_path, without attempting the Papyrus
    auto-download fallback (custom files aren't Papyrus-hosted).
    """

    def _protein_set(self):
        fake_version = MagicMock()
        fake_version.pystow_path_key = '2022.04.2'
        papyrus_params = dict(
            is3d=False, version=fake_version, plusplus=True, chunksize=None,
            source_path=None, download_progress=False,
            keep_original_files=False, disk_margin=0.10,
        )
        proteins = pl.DataFrame({'target_id': ['P1', 'P2']})
        return PapyrusProteinSet(proteins, papyrus_params, num_proteins=2)

    def test_custom_path_forwarded_as_source_path(self):
        protein_set = self._protein_set()
        with patch(
            'src.papyrus_scripts.oop.reader.read_protein_descriptors',
            return_value=pl.DataFrame(),
        ) as mock_read:
            protein_set.protein_descriptors('custom', custom_descriptor_path='custom.tsv')
        self.assertEqual(mock_read.call_args.kwargs['source_path'], 'custom.tsv')
        self.assertEqual(mock_read.call_args.kwargs['desc_type'], 'custom')

    def test_missing_custom_path_raises_without_downloading(self):
        protein_set = self._protein_set()
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_protein_descriptors',
                side_effect=ValueError('source_path must point to an existing file'),
            ),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            with self.assertRaises(ValueError):
                protein_set.protein_descriptors('custom')
        mock_download.assert_not_called()


class TestFromDataframeConvertsToPolars(unittest.TestCase):
    """from_dataframe(pandas_df, ...) must convert to pl.DataFrame - the rest
    of the library (filter methods, _validate_data_type) is polars-only.
    """

    def _from_pandas_dataset(self):
        df = pd.DataFrame({'connectivity': ['C1', 'C2'], 'Quality': ['High', 'Low']})
        with patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()):
            return PapyrusDataset.from_dataframe(df=df, is3d=False, version='2022.04.2')

    def test_bioactivity_data_is_polars(self):
        dataset = self._from_pandas_dataset()
        self.assertIsInstance(dataset.papyrus_bioactivity_data, pl.DataFrame)

    def test_keep_quality_does_not_raise(self):
        dataset = self._from_pandas_dataset()
        result = dataset.keep_quality('high').aggregate()
        self.assertEqual(list(result['connectivity']), ['C1'])


class TestPapyrusDatasetRemoveUsesConsistentFolderKey(unittest.TestCase):
    """Regression test: PapyrusDataset.remove() passed pv.version (the
    canonical new-format string, e.g. '2024.09.2') to remove_papyrus, so for
    data downloaded under an old-format key (e.g. '05.7') it resolved a
    different, non-existent folder - pystow.module() creates that folder as
    a side effect of resolving the path, leaving an empty '2024.09.2'
    directory behind next to the real '05.7' one instead of touching any
    real data. Fixed by passing pv.pystow_path_key instead, matching
    PapyrusDataset.__init__'s download branch.
    """

    def _run_remove(self, version):
        with patch('src.papyrus_scripts.oop.download.remove_papyrus') as mock_remove:
            PapyrusDataset.remove(
                version=version,
                remove_papyruspp=False, remove_bioactivities=False, remove_proteins=False,
                remove_nostereo=False, remove_stereo=False, remove_structures=False,
                remove_descriptors=[], remove_other_files=False,
                remove_version_root=False, remove_papyrus_root=False,
                force=True, progress=False,
            )
        return mock_remove

    def test_old_format_version_resolves_old_format_folder_key(self):
        mock_remove = self._run_remove('05.4')
        self.assertEqual(mock_remove.call_args.kwargs['version'], '05.4')

    def test_new_format_version_resolves_new_format_folder_key(self):
        mock_remove = self._run_remove('2022.04.2')
        self.assertEqual(mock_remove.call_args.kwargs['version'], '2022.04.2')


class TestDerivedSetReprShowsRealCount(unittest.TestCase):
    """Regression test: PapyrusMoleculeSet/PapyrusProteinSet.__repr__ checked
    isinstance(self.data, pd.DataFrame), but self.data is always a polars
    DataFrame (never pandas) for these two classes - the check never matched,
    so __repr__ always claimed "<iterator of X>" even for a concrete,
    already-materialised DataFrame.
    """

    def test_molecule_set_repr_shows_count_for_materialized_dataframe(self):
        df = pl.DataFrame({'connectivity': ['C1', 'C2'], 'mol': [None, None]})
        fake_dataset = MagicMock()
        fake_dataset.papyrus_params = {
            'is3d': False, 'version': None, 'plusplus': True,
            'chunksize': None, 'source_path': None,
            'download_progress': False, 'keep_original_files': False,
        }
        # PapyrusMoleculeSet is purely lazy - construction never touches
        # self._dataset, so .data is set directly here to simulate an
        # already-materialised set without exercising _ensure_loaded.
        mset = PapyrusMoleculeSet(fake_dataset)
        mset.data = df
        self.assertEqual(repr(mset), 'PapyrusMoleculeSet<2 molecules>')

    def test_molecule_set_repr_shows_not_yet_materialised_before_aggregate(self):
        fake_dataset = MagicMock()
        fake_dataset.papyrus_params = {
            'is3d': False, 'version': None, 'plusplus': True,
            'chunksize': None, 'source_path': None,
            'download_progress': False, 'keep_original_files': False,
        }
        mset = PapyrusMoleculeSet(fake_dataset)
        self.assertEqual(repr(mset), 'PapyrusMoleculeSet<not yet materialised>')
        fake_dataset.aggregate.assert_not_called()

    def test_protein_set_repr_shows_count_for_materialized_dataframe(self):
        df = pl.DataFrame({'target_id': ['P1', 'P2']})
        params = {'is3d': False, 'version': None, 'plusplus': True,
                  'chunksize': None, 'source_path': None}
        pset = PapyrusProteinSet(df, params, num_proteins=2)
        self.assertEqual(repr(pset), 'PapyrusProteinSet<2 proteins>')


class TestMoleculesAndMolecularDescriptorsAreLazy(unittest.TestCase):
    """PapyrusDataset.molecules()/.molecular_descriptors() used to download
    (or read) the structure/descriptor file - and materialise this
    dataset's own bioactivity data to compute ids - as soon as they were
    called. Both must now be purely lazy constructors: nothing is read or
    downloaded until aggregate()/agg()/consume_chunks()/to_dataframe() is
    called on the object they return.
    """

    def setUp(self):
        self.dataset = make_dataset()
        # A real PapyrusVersion isn't needed for these tests - only its
        # pystow_path_key, used when building the download-fallback call.
        fake_version = MagicMock()
        fake_version.pystow_path_key = '2022.04.2'
        self.dataset.papyrus_params['version'] = fake_version

    def test_molecules_touches_nothing_until_aggregate(self):
        with (
            patch('src.papyrus_scripts.oop.reader.read_molecular_structures') as mock_read,
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            mol_set = self.dataset.molecules()
            mock_read.assert_not_called()
            mock_download.assert_not_called()
        self.assertIsInstance(mol_set, PapyrusMoleculeSet)
        self.assertIsNone(mol_set.data)

    def test_molecular_descriptors_touches_nothing_until_aggregate(self):
        with (
            patch('src.papyrus_scripts.oop.reader.read_molecular_descriptors') as mock_read,
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            desc_set = self.dataset.molecular_descriptors('mold2')
            mock_read.assert_not_called()
            mock_download.assert_not_called()
        self.assertIsInstance(desc_set, PapyrusDescriptorSet)
        self.assertIsNone(desc_set.data)

    def test_molecular_descriptors_rejects_invalid_desc_type_before_downloading(self):
        """Invalid desc_type raises immediately, before any download starts."""
        with (
            patch('src.papyrus_scripts.oop.reader.read_molecular_descriptors') as mock_read,
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            with self.assertRaises(ValueError):
                self.dataset.molecular_descriptors('rdkit')
            mock_read.assert_not_called()
            mock_download.assert_not_called()

    def test_molecules_aggregate_reads_without_downloading_on_a_cache_hit(self):
        mol_set = self.dataset.molecules()
        structures = pl.DataFrame({'connectivity': [], 'mol': []})
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_structures',
                return_value=structures,
            ) as mock_read,
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=0),
        ):
            result = mol_set.aggregate()
        mock_read.assert_called_once()
        mock_download.assert_not_called()
        self.assertIs(result, structures)

    def test_molecules_aggregate_downloads_once_on_a_cache_miss(self):
        mol_set = self.dataset.molecules()
        structures = pl.DataFrame({'connectivity': [], 'mol': []})
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_structures',
                side_effect=[FileNotFoundError, structures],
            ) as mock_read,
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=0),
        ):
            result = mol_set.aggregate()
        self.assertEqual(mock_read.call_count, 2)
        mock_download.assert_called_once()
        self.assertEqual(mock_download.call_args.kwargs['structures'], True)
        self.assertIsNone(mock_download.call_args.kwargs['descriptors'])
        self.assertIs(result, structures)

    def test_molecules_aggregate_only_fetches_once_across_repeated_calls(self):
        mol_set = self.dataset.molecules()
        structures = pl.DataFrame({'connectivity': [], 'mol': []})
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_structures',
                return_value=structures,
            ) as mock_read,
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=0),
        ):
            mol_set.aggregate()
            mol_set.agg()
            mol_set.consume_chunks()
            mol_set.to_dataframe()
        mock_read.assert_called_once()

    def test_molecular_descriptors_aggregate_downloads_once_on_a_cache_miss(self):
        desc_set = self.dataset.molecular_descriptors('mold2')
        descriptors = pl.DataFrame({'connectivity': [], 'CDDD_1': []})
        with (
            patch(
                'src.papyrus_scripts.oop.reader.read_molecular_descriptors',
                side_effect=[FileNotFoundError, descriptors],
            ) as mock_read,
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            result = desc_set.aggregate()
        self.assertEqual(mock_read.call_count, 2)
        mock_download.assert_called_once()
        self.assertEqual(mock_download.call_args.kwargs['descriptors'], 'mold2')
        self.assertEqual(mock_download.call_args.kwargs['structures'], False)
        self.assertIs(result, descriptors)


class TestFullChainDefersEverythingToAggregate(unittest.TestCase):
    """Regression test for the reported scenario:
    PapyrusDataset(...).keep_quality(...).keep_accession(...)
    .molecular_descriptors(...).agg() fired two download calls - one
    eagerly at construction (for bioactivities), one at .agg() (for the
    descriptor file) - even though nothing before .agg() should touch the
    network at all. Both must now be deferred to .agg() (or an
    equivalent): building the chain must not download or read anything.

    A later regression (still open when this docstring was written) then
    had .agg() itself fire two *separate* download-and-convert cycles back
    to back - one for bioactivities (triggered by materialising the
    bioactivity stream), one for the descriptor file (triggered once
    reading it failed *after* that) - each spinning up its own
    tqdm/multiprocessing conversion pipeline, which is what actually
    produced the garbled/duplicated progress bars reported alongside this.
    Since .molecular_descriptors(...) is called before .agg() anywhere in
    the chain, .agg() must instead resolve to exactly *one* combined
    download_papyrus() call covering bioactivities, proteins and every
    descriptor set/structures requested in the chain so far.
    """

    def setUp(self):
        self.bioactivity_df = pl.DataFrame({
            'connectivity': ['C1', 'C2'],
            'target_id': ['P00533_WT', 'P00534_WT'],
            'Quality': ['High', 'Medium'],
            'Activity_ID': ['A1', 'A2'], 'source': ['chembl', 'chembl'],
            'CID': ['1', '2'], 'AID': ['10', '20'],
            'type_IC50': ['1', '1'], 'type_EC50': ['0', '0'],
            'type_KD': ['0', '0'], 'type_Ki': ['0', '0'], 'type_other': ['0', '0'],
            'relation': ['=', '='], 'pchembl_value': ['6.5', '7.0'],
            'Activity_class': [None, None],
        })
        self.mold2_df = pl.DataFrame({'connectivity': ['C1'], 'mold2_1': [1.0]})

        patches = {
            'download': patch('src.papyrus_scripts.oop.download.download_papyrus'),
            'num_rows': patch(
                'src.papyrus_scripts.oop.IO.get_num_rows_in_file', side_effect=[KeyError(), 2],
            ),
            'read_papyrus': patch(
                'src.papyrus_scripts.oop.reader.read_papyrus', return_value=self.bioactivity_df,
            ),
            'read_proteins': patch(
                'src.papyrus_scripts.oop.reader.read_protein_set',
                return_value=pl.DataFrame({'target_id': []}),
            ),
            'read_descriptors': patch(
                'src.papyrus_scripts.oop.reader.read_molecular_descriptors',
                return_value=self.mold2_df,
            ),
        }
        self.mocks = {name: p.start() for name, p in patches.items()}
        for p in patches.values():
            self.addCleanup(p.stop)

        # Real network/read calls are mocked above, so a real (already-
        # known-locally) version string is fine here - it never touches disk.
        self.dataset = PapyrusDataset(
            version='2022.04.2', plusplus=False, download_progress=True,
        )

    def test_building_the_chain_touches_nothing(self):
        self.dataset.keep_quality('high').keep_accession('P00533').molecular_descriptors('mold2')
        self.mocks['download'].assert_not_called()
        self.mocks['read_papyrus'].assert_not_called()
        self.mocks['read_proteins'].assert_not_called()
        self.mocks['read_descriptors'].assert_not_called()

    def test_agg_downloads_exactly_once_with_descriptors_included(self):
        result = (
            self.dataset
            .keep_quality('high')
            .keep_accession('P00533')
            .molecular_descriptors('mold2')
            .agg()
        )
        self.mocks['download'].assert_called_once()
        call = self.mocks['download'].call_args
        self.assertEqual(call.kwargs['descriptors'], ['mold2'])
        self.assertFalse(call.kwargs['structures'])
        self.assertIs(result, self.mold2_df)

    def test_agg_downloads_once_even_when_bioactivity_already_present(self):
        # Bioactivity/proteins are already on disk (no KeyError this time),
        # but the registered descriptor set is missing - still exactly one
        # combined download, not zero-then-one.
        self.mocks['num_rows'].side_effect = None
        self.mocks['num_rows'].return_value = 2
        with patch(
            'src.papyrus_scripts.oop.reader.molecular_descriptors_available',
            return_value=False,
        ):
            result = (
                self.dataset
                .keep_quality('high')
                .keep_accession('P00533')
                .molecular_descriptors('mold2')
                .agg()
            )
        self.mocks['download'].assert_called_once()
        self.assertEqual(self.mocks['download'].call_args.kwargs['descriptors'], ['mold2'])
        self.assertIs(result, self.mold2_df)

    def test_agg_does_not_download_when_everything_already_present(self):
        self.mocks['num_rows'].side_effect = None
        self.mocks['num_rows'].return_value = 2
        with patch(
            'src.papyrus_scripts.oop.reader.molecular_descriptors_available',
            return_value=True,
        ):
            result = (
                self.dataset
                .keep_quality('high')
                .keep_accession('P00533')
                .molecular_descriptors('mold2')
                .agg()
            )
        self.mocks['download'].assert_not_called()
        self.assertIs(result, self.mold2_df)


class TestAggTriggersDownloadForNeverBeforeSeenVersion(unittest.TestCase):
    """Regression test: on a machine that already has *some* Papyrus data
    downloaded (so utils.IO.get_downloaded_versions returns non-empty and
    process_data_version's OSError branch - "no Papyrus data found locally
    at all" - is never reached) but not the specific version requested,
    process_data_version raises ValueError instead ("Version ... is not
    available locally"). reader.read_papyrus (via _resolve_version) raises
    that same ValueError - which _PapyrusSource._ensure_loaded's except
    clause used to not catch at all, crashing .agg() outright the first
    time any given version was ever requested, instead of downloading it.
    """

    def setUp(self):
        self.bioactivity_df = pl.DataFrame({
            'connectivity': ['C1'],
            'target_id': ['P00533_WT'],
            'Quality': ['High'],
            'Activity_ID': ['A1'], 'source': ['chembl'],
            'CID': ['1'], 'AID': ['10'],
            'type_IC50': ['1'], 'type_EC50': ['0'],
            'type_KD': ['0'], 'type_Ki': ['0'], 'type_other': ['0'],
            'relation': ['='], 'pchembl_value': ['6.5'],
            'Activity_class': [None],
        })
        patches = {
            'download': patch('src.papyrus_scripts.oop.download.download_papyrus'),
            'num_rows': patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=1),
            'read_papyrus': patch(
                'src.papyrus_scripts.oop.reader.read_papyrus',
                side_effect=[
                    ValueError(
                        "Version '2022.04.2' is not available locally.\n"
                        "Downloaded versions: [2022.11.4, 2024.09.2]",
                    ),
                    self.bioactivity_df,
                ],
            ),
            'read_proteins': patch(
                'src.papyrus_scripts.oop.reader.read_protein_set',
                return_value=pl.DataFrame({'target_id': []}),
            ),
        }
        self.mocks = {name: p.start() for name, p in patches.items()}
        for p in patches.values():
            self.addCleanup(p.stop)
        self.dataset = PapyrusDataset(
            version='2022.04.2', plusplus=False, download_progress=False,
        )

    def test_agg_downloads_instead_of_crashing(self):
        result = self.dataset.keep_quality('high').agg()
        self.mocks['download'].assert_called_once()
        self.assertEqual(self.mocks['read_papyrus'].call_count, 2)
        self.assertEqual(result['connectivity'].to_list(), ['C1'])


class TestModuleHelperFunctions(unittest.TestCase):
    """Pure functions: _ensure_papyrus_version / _ceil_div / _num_chunks / _Deferred / _resolve."""

    def test_ensure_papyrus_version_passthrough(self):
        pv = IO.PapyrusVersion('2022.04.2')
        self.assertIs(oop_mod._ensure_papyrus_version(pv), pv)

    def test_ensure_papyrus_version_from_string(self):
        pv = oop_mod._ensure_papyrus_version('2022.04.2')
        self.assertIsInstance(pv, IO.PapyrusVersion)

    def test_ceil_div(self):
        self.assertEqual(oop_mod._ceil_div(10, 3), 4)
        self.assertEqual(oop_mod._ceil_div(9, 3), 3)

    def test_num_chunks_with_chunksize(self):
        self.assertEqual(oop_mod._num_chunks(10, 3), 4)

    def test_num_chunks_without_chunksize(self):
        self.assertIsNone(oop_mod._num_chunks(10, None))

    def test_deferred_get_caches_loader_result(self):
        loader = MagicMock(return_value='value')
        deferred = oop_mod._Deferred(loader=loader)
        self.assertEqual(deferred.get(), 'value')
        self.assertEqual(deferred.get(), 'value')
        loader.assert_called_once()

    def test_resolve_calls_deferred_get(self):
        deferred = oop_mod._Deferred(loader=lambda: 42)
        self.assertEqual(oop_mod._resolve(deferred), 42)

    def test_resolve_passthrough_for_non_deferred(self):
        self.assertEqual(oop_mod._resolve(42), 42)


class TestPapyrusSourceInternals(unittest.TestCase):
    """_PapyrusSource - the internal download-once-per-chain helper behind PapyrusDataset."""

    def _make_source(self):
        pv = IO.PapyrusVersion('2022.04.2')
        return oop_mod._PapyrusSource(
            pv, is3d=False, plusplus=True, chunksize=None, source_path=None,
            download_progress=False, keep_original_files=False, disk_margin=0.10,
        )

    def test_missing_registered_extras_true_when_structures_missing(self):
        source = self._make_source()
        source._need_structures = True
        with patch('src.papyrus_scripts.oop.reader.molecular_structures_available', return_value=False):
            self.assertTrue(source._missing_registered_extras())

    def test_missing_registered_extras_true_on_not_available_locally(self):
        source = self._make_source()
        source._descriptor_types = {'mold2'}
        with patch(
            'src.papyrus_scripts.oop.reader.molecular_descriptors_available',
            side_effect=FileNotFoundError,
        ):
            self.assertTrue(source._missing_registered_extras())

    def test_ensure_loaded_only_loads_once(self):
        source = self._make_source()
        with (
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=1),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()) as mock_read,
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            source._ensure_loaded()
            source._ensure_loaded()
        mock_read.assert_called_once()

    def test_get_proteins_and_get_num_rows(self):
        source = self._make_source()
        proteins = pl.DataFrame({'target_id': ['P1']})
        with (
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=5),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=proteins),
        ):
            self.assertIs(source.get_proteins(), proteins)
            self.assertEqual(source.get_num_rows(), 5)

    def test_getters_raise_if_never_populated_despite_loaded_flag(self):
        # Should-never-happen invariant: _loaded=True is only ever set right
        # after _load() populates all three fields together.
        source = self._make_source()
        source._loaded = True
        with self.assertRaises(RuntimeError):
            source.get_bioactivity()
        with self.assertRaises(RuntimeError):
            source.get_proteins()
        with self.assertRaises(RuntimeError):
            source.get_num_rows()


class TestPapyrusDatasetNumRowsResetRemoveRepr(unittest.TestCase):

    def test_num_rows_without_source_uses_params(self):
        dataset = make_dataset()
        self.assertEqual(dataset._num_rows(), 3)

    def test_num_rows_with_source_delegates(self):
        with (
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=7),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            dataset = PapyrusDataset(version='2022.04.2', download_progress=False)
            self.assertEqual(dataset._num_rows(), 7)

    def test_repr_lists_public_params(self):
        dataset = make_dataset()
        text = repr(dataset)
        self.assertIn('PapyrusDataset<', text)
        self.assertNotIn('_source', text)

    def test_reset_true_for_dataset_created_via_constructor(self):
        dataset = PapyrusDataset(version='2022.04.2', download_progress=False)
        self.assertTrue(dataset.reset())

    def test_reset_false_for_from_data_dataset(self):
        dataset = make_dataset()
        self.assertFalse(dataset.reset())

    def test_remove_with_latest_sentinel_skips_version_resolution(self):
        with patch('src.papyrus_scripts.oop.download.remove_papyrus') as mock_remove:
            PapyrusDataset.remove(
                version='latest', remove_papyruspp=False, remove_bioactivities=False,
                remove_proteins=False, remove_nostereo=False, remove_stereo=False,
                remove_structures=False, remove_descriptors=[], remove_other_files=False,
                remove_version_root=False, remove_papyrus_root=False,
            )
        self.assertEqual(mock_remove.call_args.kwargs['version'], 'latest')


class TestPapyrusDatasetProteinsAndRCSB(unittest.TestCase):

    def test_proteins_filters_to_dataset_targets(self):
        dataset = make_dataset()
        result = dataset.proteins().aggregate()
        self.assertEqual(sorted(result['target_id'].to_list()), ['P1', 'P2'])

    def test_match_rcsb_pdb_delegates_to_get_pdb_matches(self):
        dataset = make_dataset()
        structures = pd.DataFrame({'target_id': ['P1'], 'pdb_id': ['1ABC']})
        with patch('src.papyrus_scripts.oop.get_pdb_matches', return_value=structures) as mock_match:
            result = dataset.match_rcsb_pdb(update=False, progress=False)
        mock_match.assert_called_once()
        self.assertIsInstance(result, oop_mod.PapyrusPDBProteinSet)
        self.assertIs(result.data, structures)

    def test_match_rcsb_pdb_resolves_lazy_bioactivity_first(self):
        resolved = pl.DataFrame({'connectivity': ['C1'], 'target_id': ['P1']})
        dataset = make_dataset()
        dataset.papyrus_bioactivity_data = oop_mod._LazyBioactivity(loader=lambda: resolved)
        dataset.papyrus_params['num_rows'] = 1
        structures = pd.DataFrame({'target_id': ['P1'], 'pdb_id': ['1ABC']})
        with patch('src.papyrus_scripts.oop.get_pdb_matches', return_value=structures) as mock_match:
            dataset.match_rcsb_pdb(update=False, progress=False)
        self.assertIs(mock_match.call_args.args[0], resolved)


class TestPapyrusDatasetAggregateChunkedPath(unittest.TestCase):
    """aggregate()/consume_chunks()/to_dataframe() when the bioactivity data
    is still a raw chunk iterator (neither _LazyBioactivity nor an already
    materialised pl.DataFrame).
    """

    def _chunked_dataset(self):
        chunks = iter([pl.DataFrame({'a': [1]}), pl.DataFrame({'a': [2]})])
        params = dict(
            is3d=False, version=None, plusplus=True, chunksize=2,
            source_path=None, num_rows=5, download_progress=False,
            keep_original_files=False, disk_margin=0.10,
        )
        return PapyrusDataset._from_data(
            papyrus_bioactivity_data=chunks,
            papyrus_protein_data=pl.DataFrame({'target_id': []}),
            papyrus_params=params,
        )

    def test_aggregate_consumes_chunks_with_correct_total(self):
        dataset = self._chunked_dataset()
        expected = pl.DataFrame({'a': [1, 2]})
        with patch('src.papyrus_scripts.oop.preprocess.consume_chunks', return_value=expected) as mock_consume:
            result = dataset.aggregate()
        self.assertIs(result, expected)
        self.assertEqual(mock_consume.call_args.kwargs['total'], 3)  # ceil(5/2)

    def test_consume_chunks_and_to_dataframe_aliases(self):
        dataset = self._chunked_dataset()
        expected = pl.DataFrame({'a': [1, 2]})
        with patch('src.papyrus_scripts.oop.preprocess.consume_chunks', return_value=expected):
            self.assertIs(dataset.consume_chunks(), expected)
            self.assertIs(dataset.to_dataframe(), expected)


class TestFPSubSim2EngineDirectMethods(unittest.TestCase):
    """FPSubSim2Engine.__call__/_resolve_path/_ensure_loaded, and the
    optional_defaults factory-resolution path in _build_filter_method's
    generated method body (only reachable when fp is left unset - the
    PapyrusDataset wrapper methods always resolve it before delegating).
    """

    def setUp(self):
        self.fpsubsim2_class_patch = patch('src.papyrus_scripts.oop.subsim_search.FPSubSim2')
        self.fpsubsim2_class_patch.start()
        self.addCleanup(self.fpsubsim2_class_patch.stop)
        self.dataset = make_dataset()
        self.dataset.papyrus_params['version'] = IO.PapyrusVersion('2022.04.2')

    def test_call_configures_engine(self):
        engine = self.dataset._fpsubsim2
        fp = MorganFingerprint()
        result = engine(fp=fp, path='fpsubsim2.h5', progress=True)
        self.assertIs(result, engine)
        self.assertIs(engine.fp, fp)
        self.assertEqual(engine.path, 'fpsubsim2.h5')
        self.assertTrue(engine.progress)

    def test_call_defaults_fp_when_none(self):
        engine = self.dataset._fpsubsim2
        engine(fp=None, path=None, progress=False)
        self.assertIsInstance(engine.fp, MorganFingerprint)

    def test_resolve_path_raises_for_missing_parent_dir(self):
        engine = self.dataset._fpsubsim2
        fake_module = MagicMock()
        fake_module.join.return_value = Path('/nonexistent_dir_xyz/sub/file.h5')
        with patch('src.papyrus_scripts.oop.pystow.module', return_value=fake_module):
            with self.assertRaises(NotADirectoryError):
                engine._resolve_path()

    def test_resolve_path_returns_path_when_parent_exists(self):
        engine = self.dataset._fpsubsim2
        with tempfile.TemporaryDirectory() as tmp:
            fake_module = MagicMock()
            fake_module.join.return_value = Path(tmp) / 'file.h5'
            with patch('src.papyrus_scripts.oop.pystow.module', return_value=fake_module):
                path = engine._resolve_path()
            self.assertEqual(path, Path(tmp) / 'file.h5')

    def test_ensure_loaded_loads_existing_file(self):
        engine = self.dataset._fpsubsim2
        with tempfile.NamedTemporaryFile() as tmp:
            engine.path = tmp.name
            engine._ensure_loaded()
        engine.fpsubsim2.load.assert_called_once_with(fpsubsim_path=tmp.name)

    def test_ensure_loaded_creates_when_file_missing(self):
        engine = self.dataset._fpsubsim2
        engine.path = '/nonexistent_xyz/file.h5'
        engine._ensure_loaded()
        engine.fpsubsim2.create_from_papyrus.assert_called_once()

    def test_ensure_loaded_resolves_path_when_none(self):
        engine = self.dataset._fpsubsim2
        engine.path = None
        with patch.object(type(engine), '_resolve_path', return_value=Path('/nonexistent_xyz/file.h5')):
            engine._ensure_loaded()
        engine.fpsubsim2.create_from_papyrus.assert_called_once()

    def test_keep_similar_molecules_resolves_default_fingerprint_when_unset(self):
        engine = self.dataset._fpsubsim2
        with (
            patch('src.papyrus_scripts.oop.preprocess.keep_similar', return_value=pl.DataFrame()) as mock_keep,
            patch.object(type(engine), '_ensure_loaded', return_value=None),
        ):
            engine.keep_similar_molecules(smiles='CCO', threshold=0.5)
        self.assertIsInstance(mock_keep.call_args.kwargs['fingerprint'], MorganFingerprint)


class TestSimilaritySearchOffersToAddAMissingFingerprint(unittest.TestCase):
    #: made-up disk and estimate; only their proportions matter
    DISK = 500 * 1024 ** 3
    PEAK = 2 * 1024 ** 3
    ADDED = 300 * 1024 ** 2

    def _leave_free(self, fraction: float) -> None:
        """Leave *fraction* of the disk free after the peak."""
        self.free = self.PEAK + int(fraction * self.DISK)

    def setUp(self):
        fpsubsim2_class_patch = patch('src.papyrus_scripts.oop.subsim_search.FPSubSim2')
        fpsubsim2_class_patch.start()
        self.addCleanup(fpsubsim2_class_patch.stop)
        self.dataset = make_dataset()
        self.dataset.papyrus_params['version'] = IO.PapyrusVersion('2022.04.2')
        self.engine = self.dataset._fpsubsim2

        tmp = tempfile.NamedTemporaryFile(suffix='.h5', delete=False)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        self.engine.path = tmp.name  # an existing database

        self.morgan = MorganFingerprint()
        self.atom_pair = AtomPairFingerprint()
        db = self.engine.fpsubsim2
        db.available_fingerprints = {repr(self.morgan): self.morgan}
        db.fingerprint_disk_usage.return_value = subsim_search.FingerprintDiskUsage(
            added=self.ADDED, peak=self.PEAK,
        )
        # Well above the 10% margin by default
        self._leave_free(0.50)
        disk = patch(
            'src.papyrus_scripts.utils.IO.shutil.disk_usage',
            side_effect=lambda folder: shutil._ntuple_diskusage(
                self.DISK, self.DISK - self.free, self.free),
        )
        disk.start()
        self.addCleanup(disk.stop)
        self.structures = patch(
            'src.papyrus_scripts.oop.subsim_search.papyrus_structures_file',
            return_value=(Path('structures.sd.parquet'), 1234),
        )
        self.structures.start()
        self.addCleanup(self.structures.stop)
        ensure = patch.object(type(self.engine), '_ensure_structures')
        self.ensure_structures = ensure.start()
        self.addCleanup(ensure.stop)

    def _search(self, answer, method='keep_similar_molecules', fp=None, **kwargs):
        """Run *method* with *answer* typed at the prompt; return (stdout, input mock)."""
        stdout = io.StringIO()
        if isinstance(answer, str):
            input_mock = MagicMock(return_value=answer)
        else:  # an exception, raised instead of an answer
            input_mock = MagicMock(side_effect=answer)
        with (
            patch('builtins.input', input_mock),
            patch(f'src.papyrus_scripts.oop.preprocess.{method.replace("_molecules", "")}',
                  return_value=pl.DataFrame()) as target,
            contextlib.redirect_stdout(stdout),
        ):
            getattr(self.dataset, method)('c1ccccc1', fp=fp or self.atom_pair, **kwargs)
        # force never reaches preprocess.py
        self.assertNotIn('force', target.call_args.kwargs)
        return stdout.getvalue(), input_mock

    def _search_refused(self, answer, **kwargs):
        """Like _search, expecting a refusal; return (message, stdout, input mock)."""
        stdout = io.StringIO()
        input_mock = MagicMock(return_value=answer)
        with patch('builtins.input', input_mock), contextlib.redirect_stdout(stdout), \
                self.assertRaises(ValueError) as caught:
            self.dataset.keep_similar_molecules('c1ccccc1', fp=self.atom_pair, **kwargs)
        self.engine.fpsubsim2.add_fingerprint.assert_not_called()
        return str(caught.exception), stdout.getvalue(), input_mock

    def test_approval_adds_the_fingerprint_from_the_structure_file(self):
        out, asked = self._search('Y')
        asked.assert_called_once()
        self.engine.fpsubsim2.add_fingerprint.assert_called_once_with(
            self.atom_pair, Path('structures.sd.parquet'), progress=True, total=1234,
        )
        self.ensure_structures.assert_called_once()  # downloaded first if missing

    def test_lowercase_and_spelled_out_answers_count(self):
        for answer in ('y', ' yes ', 'Yes'):
            with self.subTest(answer=answer):
                self.engine.fpsubsim2.add_fingerprint.reset_mock()
                self._search(answer)
                self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_the_prompt_states_the_disk_space(self):
        out, _ = self._search('Y')
        self.assertIn('AtomPair', out)
        size = tqdm.format_sizeof  # what the banner formats with
        self.assertIn(f'Available: {size(self.free)}B', out)
        self.assertIn(f'Required:  up to {size(self.PEAK)}B', out)
        self.assertIn(f'Remaining: {size(self.free - self.PEAK)}B', out)
        self.assertIn(f'Database:  grows by up to {size(self.ADDED)}B', out)
        self.assertNotIn('safety margin', out)

    def test_refusing_raises_what_was_raised_before(self):
        for answer in ('N', 'n', '', 'maybe'):
            with self.subTest(answer=answer), self.assertRaises(ValueError) as caught:
                self._search(answer)
            message = str(caught.exception)
            self.assertIn("FPSubSim2 database does not contain fingerprint 'AtomPair'", message)
            self.assertIn(f"Available: [{repr(self.morgan)!r}]", message)  # no np.str_(...)
            self.assertIn('declined', message)
        self.engine.fpsubsim2.add_fingerprint.assert_not_called()

    def test_no_one_to_ask_counts_as_refusing(self):
        with self.assertRaises(ValueError) as caught:
            self._search(EOFError)
        self.assertIn('declined', str(caught.exception))
        self.engine.fpsubsim2.add_fingerprint.assert_not_called()

    def test_dissimilar_search_asks_too(self):
        _, asked = self._search('Y', method='keep_dissimilar_molecules')
        asked.assert_called_once()
        self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_a_fingerprint_the_database_has_is_not_asked_about(self):
        _, asked = self._search('Y', fp=self.morgan)
        asked.assert_not_called()
        self.engine.fpsubsim2.add_fingerprint.assert_not_called()

    def test_the_question_comes_when_the_filter_is_called_not_at_aggregate(self):
        with patch('builtins.input', return_value='N'), self.assertRaises(ValueError), \
                contextlib.redirect_stdout(io.StringIO()):
            self.dataset.keep_similar_molecules('c1ccccc1', fp=self.atom_pair)

    def test_low_disk_space_is_warned_about_in_the_one_question(self):
        self._leave_free(0.09)  # under the default 10% margin
        out, asked = self._search('Y')
        self.assertIn('10% of disk space kept free as a safety margin', out)
        asked.assert_called_once()  # not a second question about the disk
        self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_without_room_for_it_nothing_is_asked(self):
        self.free = self.PEAK // 2  # not even room for the peak
        for force in (False, True):
            with self.subTest(force=force):
                message, _, asked = self._search_refused('Y', force=force)
                self.assertIn('not enough disk space', message)
                asked.assert_not_called()

    def test_force_adds_without_asking(self):
        out, asked = self._search('N', force=True)  # 'N' would refuse, were it asked
        asked.assert_not_called()
        self.assertEqual(out, '')
        self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_force_works_for_dissimilar_search_too(self):
        _, asked = self._search('N', method='keep_dissimilar_molecules', force=True)
        asked.assert_not_called()
        self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_force_is_keyword_only_on_the_engine_and_defaults_to_asking(self):
        params = inspect.signature(FPSubSim2Engine.keep_similar_molecules).parameters
        self.assertEqual(params['force'].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIs(params['force'].default, False)
        self.assertIs(inspect.signature(PapyrusDataset.keep_similar_molecules).parameters['force'].default, False)

    def test_force_still_respects_the_disk_margin_like_a_download(self):
        self._leave_free(0.09)
        out, asked = self._search('Y', force=True)
        asked.assert_called_once_with('Add it anyway (Y/N): ')
        self.assertIn('Low disk space', out)
        self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_force_below_the_margin_can_still_be_declined(self):
        self._leave_free(0.09)
        message, _, _ = self._search_refused('N', force=True)
        self.assertIn("does not contain fingerprint 'AtomPair'", message)
        self.assertIn('10% disk margin', message)

    def test_the_datasets_own_disk_margin_is_used(self):
        self._leave_free(0.07)  # under 10% (the default), above 5%
        self.dataset.papyrus_params['disk_margin'] = 0.05
        out, asked = self._search('N', force=True)
        asked.assert_not_called()
        self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_a_stricter_disk_margin_asks_sooner(self):
        self._leave_free(0.20)  # respects 10%, not 25%
        self.dataset.papyrus_params['disk_margin'] = 0.25
        out, asked = self._search('Y', force=True)
        asked.assert_called_once_with('Add it anyway (Y/N): ')
        self.assertIn('25%', out)

    def test_a_zero_disk_margin_never_asks_about_the_disk(self):
        self._leave_free(0.001)  # next to nothing, but room for the peak
        self.dataset.papyrus_params['disk_margin'] = 0.0
        _, asked = self._search('N', force=True)
        asked.assert_not_called()
        self.engine.fpsubsim2.add_fingerprint.assert_called_once()

    def test_the_constructor_hands_its_disk_margin_to_the_search(self):
        with patch('src.papyrus_scripts.oop._PapyrusSource'):
            dataset = PapyrusDataset(version='2022.04.2', disk_margin=0.0)
        engine = dataset._fpsubsim2
        self.assertEqual(engine.papyrus_params['disk_margin'], 0.0)
        # and on to filtered datasets
        filtered = dataset.keep_quality('high')
        self.assertEqual(filtered._fpsubsim2.papyrus_params['disk_margin'], 0.0)

    def test_a_new_database_is_built_with_the_fingerprint_asked_for(self):
        Path(self.engine.path).unlink()
        with patch('src.papyrus_scripts.oop.reader.molecular_structures_available', return_value=True):
            self.engine.fpsubsim2.available_fingerprints = {
                repr(self.morgan): self.morgan, repr(self.atom_pair): self.atom_pair,
            }
            _, asked = self._search('Y')
        built_with = self.engine.fpsubsim2.create_from_papyrus.call_args.kwargs['fingerprint']
        self.assertEqual({repr(f) for f in built_with}, {repr(self.morgan), repr(self.atom_pair)})
        asked.assert_not_called()


class TestPapyrusMoleculeSetExtras(unittest.TestCase):

    def test_aggregate_chunked_path(self):
        dataset = make_dataset()
        mol_set = dataset.molecules()
        mol_set.data = iter([pl.DataFrame({'connectivity': ['C1']})])
        mol_set.num_rows = 5
        mol_set.papyrus_params['chunksize'] = 2
        expected = pl.DataFrame({'connectivity': ['C1']})
        with patch('src.papyrus_scripts.oop.preprocess.consume_chunks', return_value=expected) as mock_consume:
            result = mol_set.aggregate()
        self.assertIs(result, expected)
        self.assertEqual(mock_consume.call_args.kwargs['total'], 3)  # ceil(5/2)

    def test_repr_iterator_branch(self):
        dataset = make_dataset()
        mol_set = dataset.molecules()
        mol_set.data = iter([pl.DataFrame({'connectivity': ['C1']})])
        self.assertIn('iterator of molecules', repr(mol_set))

    def test_aggregate_raises_if_never_populated_despite_ensure_loaded(self):
        # Should-never-happen invariant: _ensure_loaded() always sets .data
        # unless it raises first.
        dataset = make_dataset()
        mol_set = dataset.molecules()
        with patch.object(mol_set, '_ensure_loaded', return_value=None):
            with self.assertRaises(RuntimeError):
                mol_set.aggregate()

    def test_molecular_descriptors_registers_with_source(self):
        with (
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=1),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            dataset = PapyrusDataset(version='2022.04.2', download_progress=False)
        mol_set = dataset.molecules()
        desc_set = mol_set.molecular_descriptors('mold2')
        self.assertIsInstance(desc_set, PapyrusDescriptorSet)
        self.assertIn('mold2', dataset.papyrus_params['_source']._descriptor_types)

    def test_molecular_descriptors_invalid_desc_type_not_registered_with_source(self):
        with (
            patch('src.papyrus_scripts.oop.IO.get_num_rows_in_file', return_value=1),
            patch('src.papyrus_scripts.oop.reader.read_papyrus', return_value=pl.DataFrame()),
            patch('src.papyrus_scripts.oop.reader.read_protein_set', return_value=pl.DataFrame()),
        ):
            dataset = PapyrusDataset(version='2022.04.2', download_progress=False)
        mol_set = dataset.molecules()
        with self.assertRaises(ValueError):
            mol_set.molecular_descriptors('rdkit')
        self.assertNotIn('rdkit', dataset.papyrus_params['_source']._descriptor_types)


class TestPapyrusDescriptorSetExtras(unittest.TestCase):

    def _desc_set(self):
        dataset = make_dataset()
        return dataset.molecular_descriptors('mold2')

    def test_ensure_loaded_skips_when_already_loaded(self):
        desc_set = self._desc_set()
        desc_set.data = pl.DataFrame({'connectivity': ['C1']})
        with patch('src.papyrus_scripts.oop.reader.read_molecular_descriptors') as mock_read:
            desc_set._ensure_loaded(progress=False)
        mock_read.assert_not_called()

    def test_consume_chunks_and_to_dataframe_aliases(self):
        desc_set = self._desc_set()
        desc_set.data = pl.DataFrame({'connectivity': ['C1']})
        expected = pl.DataFrame({'connectivity': ['C1']})
        with patch('src.papyrus_scripts.oop.preprocess.consume_chunks', return_value=expected):
            self.assertIs(desc_set.consume_chunks(), expected)
            self.assertIs(desc_set.to_dataframe(), expected)

    def test_repr_not_yet_materialised(self):
        desc_set = self._desc_set()
        self.assertIn('not yet materialised', repr(desc_set))

    def test_aggregate_raises_if_never_populated_despite_ensure_loaded(self):
        desc_set = self._desc_set()
        with patch.object(desc_set, '_ensure_loaded', return_value=None):
            with self.assertRaises(RuntimeError):
                desc_set.aggregate()

    def test_repr_materialised(self):
        desc_set = self._desc_set()
        desc_set.data = pl.DataFrame({'connectivity': ['C1']})
        text = repr(desc_set)
        self.assertNotIn('not yet materialised', text)
        self.assertIn('mold2', text)


class TestPapyrusProteinSetAndPDBProteinSet(unittest.TestCase):

    def test_protein_set_aggregate_chunked_path_and_aliases(self):
        chunks = iter([pl.DataFrame({'target_id': ['P1']})])
        pset = PapyrusProteinSet(chunks, {'chunksize': 2}, num_proteins=5)
        expected = pl.DataFrame({'target_id': ['P1']})
        with patch('src.papyrus_scripts.oop.preprocess.consume_chunks', return_value=expected) as mock_consume:
            self.assertIs(pset.aggregate(), expected)
            self.assertIs(pset.agg(), expected)
            self.assertIs(pset.consume_chunks(), expected)
            self.assertIs(pset.to_dataframe(), expected)
        self.assertEqual(mock_consume.call_args.kwargs['total'], 3)  # ceil(5/2)

    def test_protein_set_repr_iterator_branch(self):
        pset = PapyrusProteinSet(iter([]), {'chunksize': None}, num_proteins=0)
        self.assertIn('iterator of proteins', repr(pset))

    def test_pdb_protein_set_with_dataframe(self):
        df = pd.DataFrame({'target_id': ['P1']})
        pset = PapyrusPDBProteinSet(df, {'chunksize': None})
        self.assertEqual(pset.num_rows, 1)
        self.assertIs(pset.aggregate(), df)
        self.assertIs(pset.agg(), df)
        self.assertIs(pset.consume_chunks(), df)
        self.assertIs(pset.to_dataframe(), df)
        self.assertIn('1 protein structures', repr(pset))

    def test_pdb_protein_set_with_iterator(self):
        df = pd.DataFrame({'target_id': ['P1']})
        chunks = iter([df])
        pset = PapyrusPDBProteinSet(chunks, {'chunksize': 2})
        self.assertIsNone(pset.num_rows)
        self.assertIn('iterator of protein structures', repr(pset))
        expected = pd.DataFrame({'target_id': ['P1', 'P2']})
        with patch('src.papyrus_scripts.oop.preprocess.consume_chunks', return_value=expected) as mock_consume:
            self.assertIs(pset.aggregate(), expected)
        self.assertIsNone(mock_consume.call_args.kwargs['total'])  # num_rows None -> _num_chunks None


class TestProteinDescriptorsDoNotLoopOnABadType(unittest.TestCase):

    def _protein_set(self):
        params = dict(
            version=IO.PapyrusVersion(version='2024.09.2'), is3d=False, plusplus=True,
            chunksize=None, source_path=None, download_progress=False,
            keep_original_files=False, disk_margin=0.10,
        )
        return PapyrusProteinSet(
            pl.DataFrame({'target_id': ['P1']}), params, num_proteins=1,
        )

    def test_unknown_descriptor_raises_without_downloading_anything(self):
        with patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download:
            with self.assertRaises(ValueError) as ctx:
                self._protein_set().protein_descriptors('propdec')
        mock_download.assert_not_called()
        self.assertIn('propdec', str(ctx.exception))

    def test_a_prodec_descriptor_object_needs_no_download(self):
        # Computed from the sequences
        expected = pl.DataFrame({'target_id': ['P1'], 'BLOSUM1': [0.5]})
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.reader.read_protein_descriptors',
                  return_value=expected),
        ):
            result = self._protein_set().protein_descriptors(MagicMock(spec=prodec.Descriptor))
        self.assertIs(result, expected)
        mock_download.assert_not_called()

    def test_a_missing_file_is_downloaded_once_and_the_error_then_propagates(self):
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.reader.read_protein_descriptors',
                  side_effect=FileNotFoundError('no unirep file')) as mock_read,
        ):
            with self.assertRaises(FileNotFoundError):
                self._protein_set().protein_descriptors('unirep')
        self.assertEqual(mock_download.call_count, 1)
        self.assertEqual(mock_read.call_count, 2)

    def test_a_download_that_fixes_the_read_returns_the_descriptors(self):
        expected = pl.DataFrame({'target_id': ['P1'], 'UniRep_1': [0.5]})
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.reader.read_protein_descriptors',
                  side_effect=[FileNotFoundError('not yet'), expected]),
        ):
            result = self._protein_set().protein_descriptors('unirep')
        self.assertIs(result, expected)
        self.assertEqual(mock_download.call_count, 1)

    def test_a_readable_descriptor_is_not_downloaded_at_all(self):
        expected = pl.DataFrame({'target_id': ['P1'], 'UniRep_1': [0.5]})
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.reader.read_protein_descriptors',
                  return_value=expected),
        ):
            result = self._protein_set().protein_descriptors('unirep')
        self.assertIs(result, expected)
        mock_download.assert_not_called()


class TestFpSubSim2BuildDoesNotDownloadOnItsOwnErrors(unittest.TestCase):
    """A failing build raises without downloading or rebuilding."""

    def _engine(self):
        engine = FPSubSim2Engine.__new__(FPSubSim2Engine)
        engine.papyrus_params = dict(
            version=IO.PapyrusVersion(version='2024.09.2'), is3d=False,
            source_path=None, download_progress=False, keep_original_files=False,
            disk_margin=0.10,
        )
        engine.fp = MorganFingerprint()
        engine.path = Path('nonexistent_fpsubsim2.h5')
        engine.progress = False
        engine.fpsubsim2 = MagicMock()
        return engine

    def test_a_failing_build_is_reported_as_itself(self):
        engine = self._engine()
        engine.fpsubsim2.create_from_papyrus.side_effect = PermissionError('held open')
        with (
            patch('src.papyrus_scripts.oop.reader.molecular_structures_available',
                  return_value=True),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            with self.assertRaises(PermissionError):
                engine.create_fp_subsim_search()
        mock_download.assert_not_called()
        self.assertEqual(engine.fpsubsim2.create_from_papyrus.call_count, 1)

    def test_missing_structures_are_downloaded_before_building(self):
        engine = self._engine()
        with (
            patch('src.papyrus_scripts.oop.reader.molecular_structures_available',
                  return_value=False),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            engine.create_fp_subsim_search()
        mock_download.assert_called_once()
        self.assertTrue(mock_download.call_args.kwargs['structures'])
        self.assertEqual(engine.fpsubsim2.create_from_papyrus.call_count, 1)

    def test_present_structures_are_not_downloaded_again(self):
        engine = self._engine()
        with (
            patch('src.papyrus_scripts.oop.reader.molecular_structures_available',
                  return_value=True),
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
        ):
            engine.create_fp_subsim_search()
        mock_download.assert_not_called()
        engine.fpsubsim2.create_from_papyrus.assert_called_once()


class TestProteinDescriptorsPerVersion(unittest.TestCase):
    """ProDEC descriptors only exist from 2022.11 on."""

    def _protein_set(self, version):
        params = dict(
            version=IO.PapyrusVersion(version=version), is3d=False, plusplus=True,
            chunksize=None, source_path=None, download_progress=False,
            keep_original_files=False, disk_margin=0.10,
        )
        return PapyrusProteinSet(
            pl.DataFrame({'target_id': ['P1']}), params, num_proteins=1,
        )

    def test_prodec_on_a_release_without_it_raises_without_downloading(self):
        with patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download:
            with self.assertRaises(ValueError) as ctx:
                self._protein_set('2022.04.2').protein_descriptors('prodec')
        mock_download.assert_not_called()
        self.assertIn('2022.04.2', str(ctx.exception))

    def test_prodec_on_a_release_with_it_is_read(self):
        expected = pl.DataFrame({'target_id': ['P1'], 'ProDEC_1': [1.5]})
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.reader.read_protein_descriptors',
                  return_value=expected) as mock_read,
        ):
            result = self._protein_set('2024.09.2').protein_descriptors('prodec')
        self.assertIs(result, expected)
        mock_download.assert_not_called()
        self.assertEqual(mock_read.call_args.kwargs['desc_type'], 'prodec')

    def test_prodec_is_downloaded_once_when_the_release_has_it_but_the_file_is_missing(self):
        expected = pl.DataFrame({'target_id': ['P1'], 'ProDEC_1': [1.5]})
        with (
            patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download,
            patch('src.papyrus_scripts.oop.reader.read_protein_descriptors',
                  side_effect=[FileNotFoundError('not yet'), expected]),
        ):
            result = self._protein_set('2022.11.1').protein_descriptors('prodec')
        self.assertIs(result, expected)
        self.assertEqual(mock_download.call_count, 1)
        self.assertEqual(mock_download.call_args.kwargs['descriptors'], 'prodec')


class TestMolecularDescriptorTypeIsCheckedUpFront(unittest.TestCase):

    @staticmethod
    def _dataset(is3d):
        dataset = make_dataset()
        dataset.papyrus_params['is3d'] = is3d
        return dataset

    def test_unknown_descriptor_name_is_refused_at_construction(self):
        with self.assertRaises(ValueError) as ctx:
            self._dataset(False).molecular_descriptors('mold3')
        self.assertIn('mold3', str(ctx.exception))

    def test_two_dimensional_only_descriptor_is_refused_for_a_3d_dataset(self):
        # Papyrus ships mold2 and CDDD for the 2D set only.
        for desc_type in ('mold2', 'cddd'):
            with self.subTest(desc_type=desc_type):
                with patch('src.papyrus_scripts.oop.download.download_papyrus') as mock_download:
                    with self.assertRaises(ValueError) as ctx:
                        self._dataset(True).molecular_descriptors(desc_type)
                mock_download.assert_not_called()
                self.assertIn(desc_type, str(ctx.exception))

    def test_the_same_descriptor_is_accepted_for_a_2d_dataset(self):
        for desc_type in ('mold2', 'cddd', 'mordred', 'fingerprint', 'all'):
            with self.subTest(desc_type=desc_type):
                self.assertIsNotNone(self._dataset(False).molecular_descriptors(desc_type))

    def test_all_is_accepted_in_3d_since_it_reads_whichever_apply(self):
        self.assertIsNotNone(self._dataset(True).molecular_descriptors('all'))

    def test_descriptors_shipped_in_both_dimensions_are_accepted_in_3d(self):
        for desc_type in ('mordred', 'fingerprint'):
            with self.subTest(desc_type=desc_type):
                self.assertIsNotNone(self._dataset(True).molecular_descriptors(desc_type))


class TestPapyrusDatasetVersions(unittest.TestCase):
    """versions() maps each version to whether it is downloaded."""

    @staticmethod
    def _versions(links, downloaded, **kwargs):
        """Run PapyrusDataset.versions() against a fake links.json/versions.json."""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'papyrus').mkdir()
            with open(Path(d) / 'papyrus' / 'versions.json', 'w') as fh:
                json.dump(downloaded, fh)
            with patch('src.papyrus_scripts.utils.IO.get_papyrus_links',
                       return_value={key: {} for key in links}):
                return PapyrusDataset.versions(source_path=d, **kwargs)

    def test_downloaded_versions_are_true_others_false(self):
        result = self._versions(['2022.04.2', '2022.08.3'], ['2022.04.2'])
        self.assertEqual(result, {'2022.04.2': True, '2022.08.3': False})

    def test_keys_are_canonical_and_sorted_oldest_first(self):
        # '05.4' and '2022.04.2' must collapse into one entry
        result = self._versions(['2022.11.4', '05.4', '2022.04.2'], [])
        self.assertEqual(list(result), ['2022.04.2', '2022.11.4'])

    def test_version_only_available_locally_is_listed(self):
        result = self._versions(['2022.08.3'], ['2022.04.2'])
        self.assertEqual(result, {'2022.04.2': True, '2022.08.3': False})

    def test_unresolvable_online_version_is_skipped(self):
        result = self._versions(['2022.04.2', '9999.99.1'], [])
        self.assertEqual(result, {'2022.04.2': False})

    def test_offline_flag_is_forwarded(self):
        with patch('src.papyrus_scripts.utils.IO.get_papyrus_links', return_value={}) as mock_links:
            PapyrusDataset.versions(offline=True)
        self.assertTrue(mock_links.call_args.kwargs['offline'])

    def test_unreadable_metadata_yields_empty_mapping(self):
        with patch('src.papyrus_scripts.utils.IO.get_papyrus_links', side_effect=OSError), \
             patch('src.papyrus_scripts.utils.IO.get_downloaded_versions', side_effect=OSError):
            self.assertEqual(PapyrusDataset.versions(), {})


if __name__ == '__main__':
    unittest.main()
