# -*- coding: utf-8 -*-

"""Unit tests for papyrus_scripts.utils.IO.

These tests avoid network access and real Papyrus downloads: pystow's home
directory is redirected to a temporary folder, and offline fixture files
(the ones shipped with the package) are used for version/alias resolution.
"""

import ctypes
import gzip
import io
import json
import lzma
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from pathlib import Path
from unittest import mock

import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem

from src.papyrus_scripts.utils import IO


class TestConvertXzToParquet(unittest.TestCase):
    """convert_xz_to_parquet streams pandas.read_csv chunks to a ParquetWriter."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_unschema_dcolumn_with_late_na_does_not_crash(self):
        # Upcast to float64
        years = [str(2000 + i % 20) for i in range(150)] + ['NA'] + ['2015'] * 10
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(len(years))],
            'Year': years,
        })
        xz_path = Path(self._tmpdir.name) / 'test.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())

        out_path = Path(self._tmpdir.name) / 'test.parquet'
        # schema_overrides covers 'connectivity' only, mirroring a real
        # data_types.json that doesn't yet know about 'Year'.
        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={'connectivity': pl.Utf8},
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.height, len(years))
        self.assertEqual(result.schema['Year'], pl.Float64)
        expected = [None if y == 'NA' else float(y) for y in years]
        self.assertEqual(result['Year'].to_list(), expected)

    def test_schema_override_keeps_column_integer_despite_nulls(self):
        # The nullable-dtype counterpart of the test above: an explicit
        # pl.Int64 override maps to pandas' nullable "Int64" dtype, so the
        # column stays integer-typed (with real nulls) instead of
        # upcasting to float64.
        years = [str(2000 + i % 20) for i in range(150)] + ['NA'] + ['2015'] * 10
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(len(years))],
            'Year': years,
        })
        xz_path = Path(self._tmpdir.name) / 'test_int.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'test_int.parquet'
        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={'connectivity': pl.Utf8, 'Year': pl.Int64},
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.schema['Year'], pl.Int64)
        expected = [None if y == 'NA' else int(y) for y in years]
        self.assertEqual(result['Year'].to_list(), expected)

    def test_cross_chunk_dtype_drift_is_healed_by_forcing_string(self):
        # Year infers int64, then string
        years = [str(2000 + i % 20) for i in range(150)] + ['NA'] + ['2015'] * 10
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(len(years))],
            'Year': years,
        })
        xz_path = Path(self._tmpdir.name) / 'drift.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'drift.parquet'

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={'connectivity': pl.Utf8}, null_values=[],
            chunksize=50,
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.height, len(years))
        self.assertEqual(result.schema['Year'], pl.Utf8)
        self.assertEqual(result['Year'].to_list(), years)
        # No stray temp files left behind.
        self.assertEqual(list(Path(self._tmpdir.name).glob('drift.parquet*')), [out_path])

    def test_failed_conversion_leaves_no_file_at_output_path(self):
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(120)],
            'Year': [2000 + i % 20 for i in range(120)],
        })
        xz_path = Path(self._tmpdir.name) / 'crash.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'crash.parquet'

        real_write_table = pq.ParquetWriter.write_table
        calls = []

        def flaky_write_table(self, table, **kwargs):
            calls.append(table)
            if len(calls) == 2:
                raise OSError('simulated failure mid-write')
            return real_write_table(self, table, **kwargs)

        # Pandas path
        with (
            mock.patch.object(IO, '_x2p', None),
            mock.patch.object(pq.ParquetWriter, 'write_table', flaky_write_table),
            self.assertRaises(OSError),
        ):
            IO.convert_xz_to_parquet(
                xz_path, out_path, separator='\t',
                schema_overrides={'connectivity': pl.Utf8, 'Year': pl.Int64},
                chunksize=50,
            )
        self.assertFalse(out_path.exists())
        # No stray temp files left behind either.
        self.assertEqual(list(Path(self._tmpdir.name).glob('crash.parquet*')), [])

    @unittest.skipIf(IO._x2p is None, 'xz_to_parquet is not installed')
    def test_failed_conversion_leaves_no_file_with_the_fast_converter(self):
        xz_path = self._write_source('crash_fast.tsv.xz')
        out_path = Path(self._tmpdir.name) / 'crash_fast.parquet'
        with (
            mock.patch.object(IO._x2p, 'convert', side_effect=OSError('simulated failure')),
            self.assertRaises(OSError),
        ):
            IO.convert_xz_to_parquet(xz_path, out_path, separator='\t')
        self.assertFalse(out_path.exists())
        self.assertEqual(list(Path(self._tmpdir.name).glob('crash_fast.parquet*')), [])

    def test_null_values_override_disables_na_default(self):
        # Explicit null_values=[] must be respected as-is (e.g. so 'NA'
        # stays a literal string rather than becoming null).
        df = pl.DataFrame({'a': ['1', '2'], 'label': ['NA', 'ok']})
        xz_path = Path(self._tmpdir.name) / 'test2.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'test2.parquet'
        IO.convert_xz_to_parquet(xz_path, out_path, separator='\t', null_values=[])
        result = pl.read_parquet(out_path)
        self.assertEqual(result['label'].to_list(), ['NA', 'ok'])

    def test_empty_field_in_numeric_column_with_null_values_kept(self):
        # Empty integer fields are null, text keeps ''
        df = pl.DataFrame({
            'target_id': [f'P{i}_WT' for i in range(4)],
            'HGNC_symbol': ['A', '', 'NA', 'D'],
            'Length': ['100', '', '300', ''],
        })
        xz_path = Path(self._tmpdir.name) / 'proteins.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'proteins.parquet'

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={
                'target_id': pl.Utf8, 'HGNC_symbol': pl.Utf8, 'Length': pl.UInt16,
            },
            null_values=[], chunksize=2,
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.schema['Length'], pl.UInt16)
        self.assertEqual(result['Length'].to_list(), [100, None, 300, None])
        self.assertEqual(result['HGNC_symbol'].to_list(), ['A', '', 'NA', 'D'])
        self.assertEqual(result['HGNC_symbol'].null_count(), 0)

    def test_empty_field_in_float_column_with_null_values_kept(self):
        df = pl.DataFrame({
            'label': ['x', '', 'z'],
            'value': ['1.5', '', '3.5'],
        })
        xz_path = Path(self._tmpdir.name) / 'floats.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'floats.parquet'

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={'label': pl.Utf8, 'value': pl.Float64},
            null_values=[],
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result['value'].to_list(), [1.5, None, 3.5])
        self.assertEqual(result['label'].to_list(), ['x', '', 'z'])

    def test_legitimately_quoted_multiline_field_is_reconstructed_not_split(self):
        text = (
            'connectivity\tvalue\n'
            'C1\tnormal\n'
            'C2\t"multi\nline value with a literal "" quote inside"\n'
            'C3\tnormal2\n'
        )
        xz_path = Path(self._tmpdir.name) / 'quotes.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(text.encode())
        out_path = Path(self._tmpdir.name) / 'quotes.parquet'

        IO.convert_xz_to_parquet(xz_path, out_path, separator='\t')
        result = pl.read_parquet(out_path)
        self.assertEqual(result.height, 3)
        self.assertEqual(result['connectivity'].to_list(), ['C1', 'C2', 'C3'])
        self.assertEqual(result['value'][1], 'multi\nline value with a literal " quote inside')

    def test_small_chunksize_matches_large_chunksize(self):
        n = 500
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(n)],
            'Year': [str(2000 + i % 20) if i != n // 2 else 'NA' for i in range(n)],
            'value': [i / 3 for i in range(n)],
        })
        xz_path = Path(self._tmpdir.name) / 'chunk_test.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        schema_overrides = {'connectivity': pl.Utf8, 'Year': pl.Int64, 'value': pl.Float64}

        large_chunk_out = Path(self._tmpdir.name) / 'large_chunk.parquet'
        IO.convert_xz_to_parquet(
            xz_path, large_chunk_out, separator='\t',
            schema_overrides=schema_overrides, chunksize=10_000,
        )
        large_chunk = pl.read_parquet(large_chunk_out)

        small_chunk_out = Path(self._tmpdir.name) / 'small_chunk.parquet'
        IO.convert_xz_to_parquet(
            xz_path, small_chunk_out, separator='\t',
            schema_overrides=schema_overrides, chunksize=17,
        )
        small_chunk = pl.read_parquet(small_chunk_out)

        self.assertEqual(small_chunk.schema, large_chunk.schema)
        self.assertTrue(small_chunk.equals(large_chunk))
        self.assertEqual(small_chunk.height, n)
        self.assertEqual(small_chunk['Year'].null_count(), 1)

    def test_progress_bar_options_do_not_affect_output(self):
        # total/leave/ncols only affect how the progress bar is displayed -
        # passing them (as download_papyrus does, with an approximate total
        # from data_size.json) must not change the converted data.
        n = 50
        df = pl.DataFrame({'connectivity': [f'C{i}' for i in range(n)]})
        xz_path = Path(self._tmpdir.name) / 'progress_opts.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'progress_opts.parquet'

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            progress=True, total=n, leave=False, ncols=60,
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.height, n)

    def test_int_schema_column_with_integral_floats_downcasts_to_int(self):
        # A column formatted with a trailing ".0" (e.g. "1.0") for every
        # value is still a real integer column - it must come out as such,
        # not stay float just because of how it happened to be formatted.
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(120)],
            'count': [f'{i}.0' for i in range(120)],
        })
        xz_path = Path(self._tmpdir.name) / 'int_as_float_text.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'int_as_float_text.parquet'

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={'connectivity': pl.Utf8, 'count': pl.Int64},
            chunksize=50,
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.schema['count'], pl.Int64)
        self.assertEqual(result['count'].to_list(), list(range(120)))

    def test_int_schema_column_with_genuine_fraction_does_not_crash(self):
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(120)],
            'score': [i + 0.5 for i in range(120)],
        })
        xz_path = Path(self._tmpdir.name) / 'genuine_fraction.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'genuine_fraction.parquet'

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={'connectivity': pl.Utf8, 'score': pl.Int64},
            chunksize=50,
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.schema['score'], pl.Float64)
        self.assertEqual(result['score'].to_list(), [i + 0.5 for i in range(120)])

    def test_int_schema_fraction_appearing_in_a_later_chunk_is_healed(self):
        values = [float(i) for i in range(120)]
        values[100] = 100.5
        df = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(120)],
            'score': values,
        })
        xz_path = Path(self._tmpdir.name) / 'late_fraction.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'late_fraction.parquet'

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            schema_overrides={'connectivity': pl.Utf8, 'score': pl.Int64},
            chunksize=50,
        )
        result = pl.read_parquet(out_path)
        self.assertEqual(result.schema['score'], pl.Float64)
        self.assertEqual(result['score'].to_list(), values)

    def _write_source(self, name: str) -> Path:
        df = pl.DataFrame({'connectivity': ['C1', 'C2'], 'value': [1, 2]})
        xz_path = Path(self._tmpdir.name) / name
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df.write_csv(separator='\t').encode())
        return xz_path

    def test_temp_filename_is_unique_per_call(self):
        # Two concurrent conversions of the same output_file (e.g. two
        # processes each lazily reading the same not-yet-converted file)
        # must not race on the same '.converting' temp path.
        xz_path = self._write_source('unique.tsv.xz')
        out_path = Path(self._tmpdir.name) / 'unique.parquet'
        seen_tmp_names = []
        real_replace = Path.replace

        def spy_replace(self_path, target):
            seen_tmp_names.append(self_path.name)
            return real_replace(self_path, target)

        with mock.patch.object(Path, 'replace', spy_replace):
            IO.convert_xz_to_parquet(xz_path, out_path, separator='\t')
            IO.convert_xz_to_parquet(xz_path, out_path, separator='\t')
        self.assertEqual(len(seen_tmp_names), 2)
        self.assertNotEqual(seen_tmp_names[0], seen_tmp_names[1])
        for name in seen_tmp_names:
            self.assertTrue(name.startswith('unique.parquet.'))
            self.assertTrue(name.endswith('.converting'))

    def test_stale_converting_file_from_a_different_run_is_cleaned_up(self):
        # A '.converting' file matching output_file's name but under a
        # different pid/uuid (i.e. left behind by a previous crashed or
        # interrupted run) must be removed, not accumulate forever.
        xz_path = self._write_source('stale.tsv.xz')
        out_path = Path(self._tmpdir.name) / 'stale.parquet'
        stale = out_path.with_name('stale.parquet.99999.deadbeef.converting')
        stale.write_bytes(b'leftover from a crashed run')

        IO.convert_xz_to_parquet(xz_path, out_path, separator='\t')

        self.assertFalse(stale.exists())
        self.assertTrue(out_path.is_file())

    def test_on_progress_and_on_reset_callbacks_invoked(self):
        xz_path = self._write_source('callback.tsv.xz')
        out_path = Path(self._tmpdir.name) / 'callback.parquet'
        progress_calls = []
        reset_calls = []

        IO.convert_xz_to_parquet(
            xz_path, out_path, separator='\t',
            on_progress=progress_calls.append, on_reset=lambda: reset_calls.append(True),
        )

        self.assertTrue(progress_calls)
        self.assertEqual(reset_calls, [True])

    def test_header_only_input_produces_empty_parquet(self):
        df_empty = pl.DataFrame({'connectivity': [], 'value': []})
        xz_path = Path(self._tmpdir.name) / 'empty.tsv.xz'
        with lzma.open(xz_path, 'wb') as fh:
            fh.write(df_empty.write_csv(separator='\t').encode())
        out_path = Path(self._tmpdir.name) / 'empty.parquet'

        IO.convert_xz_to_parquet(xz_path, out_path, separator='\t')

        result = pq.read_table(out_path)
        self.assertEqual(result.num_rows, 0)


class _StubXzToParquet:
    """Stub for the xz_to_parquet module, recording calls and replaying progress."""

    class SchemaError(RuntimeError):
        pass

    class CsvParseError(RuntimeError):
        pass

    def __init__(self, row_totals=(), raise_schema_error=False, raise_parse_error=False):
        self.calls = []
        self._row_totals = row_totals
        self._raise_schema_error = raise_schema_error
        self._raise_parse_error = raise_parse_error

    def convert(self, input_path, output_path, **kwargs):
        self.calls.append(kwargs)
        if self._raise_schema_error:
            raise self.SchemaError('file holds a column the schema does not name')
        if self._raise_parse_error:
            raise self.CsvParseError(
                "value '0.5' of integer column 'value' (Int64) has non-zero decimals")
        callback = kwargs.get('progress')
        if callback is not None:
            for running_total in self._row_totals:
                callback({'rows': running_total, 'done': False})
        Path(output_path).write_bytes(b'stub-parquet-bytes')
        return {'rows_written': self._row_totals[-1] if self._row_totals else 0}


class TestConvertXzToParquetDispatch(unittest.TestCase):
    """convert_xz_to_parquet uses xz_to_parquet, falling back to pandas when needed."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.xz_path = Path(self._tmpdir.name) / 'test.tsv.xz'
        frame = pl.DataFrame({
            'connectivity': [f'C{i}' for i in range(20)],
            'value': [float(i) for i in range(20)],
        })
        with lzma.open(self.xz_path, 'wb') as fh:
            fh.write(frame.write_csv(separator='\t').encode())
        self.out_path = Path(self._tmpdir.name) / 'test.parquet'

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_forwards_the_expected_arguments(self):
        stub = _StubXzToParquet()
        schema = {'connectivity': pl.Utf8, 'value': pl.Float64}
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(
                self.xz_path, self.out_path, separator='\t',
                schema_overrides=schema, default_dtype=pl.Float64,
            )
        self.assertEqual(len(stub.calls), 1)
        kwargs = stub.calls[0]
        self.assertEqual(kwargs['delimiter'], '\t')
        self.assertEqual(kwargs['columns'], schema)
        self.assertEqual(kwargs['default_dtype'], pl.Float64)
        # A file may lack some schema columns
        self.assertEqual(kwargs['missing_columns'], 'ignore')
        # Some releases hold "1.0" in integer columns
        self.assertTrue(kwargs['truncate_zero_decimals'])
        # '' is rejected as an explicit null value
        self.assertEqual(kwargs['null_values'], ['NA'])

    def test_statistics_only_for_narrow_schemas(self):
        narrow = _StubXzToParquet()
        with mock.patch.object(IO, '_x2p', narrow):
            IO.convert_xz_to_parquet(
                self.xz_path, self.out_path, separator='\t',
                schema_overrides={f'c{i}': pl.Float64 for i in range(8)},
            )
        self.assertEqual(narrow.calls[0]['statistics'], 'chunk')

        wide = _StubXzToParquet()
        with mock.patch.object(IO, '_x2p', wide):
            IO.convert_xz_to_parquet(
                self.xz_path, self.out_path, separator='\t',
                schema_overrides={f'c{i}': pl.Float64 for i in range(500)},
            )
        self.assertEqual(wide.calls[0]['statistics'], 'none')

    def test_dictionary_columns_are_forwarded(self):
        stub = _StubXzToParquet()
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(
                self.xz_path, self.out_path, separator='\t',
                dictionary_columns=['connectivity'],
            )
        self.assertEqual(stub.calls[0]['dictionary_encoding'], ['connectivity'])

    def test_without_a_list_the_conversion_chooses_its_own_encodings(self):
        stub = _StubXzToParquet()
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(self.xz_path, self.out_path, separator='\t')
        # Absent rather than None, which xz_to_parquet rejects
        self.assertNotIn('dictionary_encoding', stub.calls[0])

    def test_on_progress_receives_deltas_not_running_totals(self):
        stub = _StubXzToParquet(row_totals=(100, 250, 250, 400))
        seen = []
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(
                self.xz_path, self.out_path, separator='\t',
                on_progress=seen.append,
            )
        # A repeated running total is not reported
        self.assertEqual(seen, [100, 150, 150])

    def test_falls_back_when_empty_string_must_stay_a_value(self):
        # xz_to_parquet always reads '' as null
        stub = _StubXzToParquet()
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(
                self.xz_path, self.out_path, separator='\t', null_values=[],
            )
        self.assertEqual(stub.calls, [])
        self.assertEqual(pl.read_parquet(self.out_path).height, 20)

    def test_falls_back_when_package_is_not_installed(self):
        with mock.patch.object(IO, '_x2p', None):
            IO.convert_xz_to_parquet(self.xz_path, self.out_path, separator='\t')
        self.assertEqual(pl.read_parquet(self.out_path).height, 20)

    def test_schema_error_falls_back_instead_of_failing(self):
        # Unknown columns are inferred by pandas rather than failing
        stub = _StubXzToParquet(raise_schema_error=True)
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(self.xz_path, self.out_path, separator='\t')
        self.assertEqual(len(stub.calls), 1)
        result = pl.read_parquet(self.out_path)
        self.assertEqual(result.height, 20)
        self.assertEqual(result.columns, ['connectivity', 'value'])

    def test_parse_error_falls_back_instead_of_failing(self):
        # Pandas widens the column instead
        stub = _StubXzToParquet(raise_parse_error=True)
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(self.xz_path, self.out_path, separator='\t')
        self.assertEqual(len(stub.calls), 1)
        self.assertEqual(pl.read_parquet(self.out_path).height, 20)

    def test_the_fallback_announces_one_restart(self):
        # The caller's progress bar is reset exactly once.
        resets = []
        stub = _StubXzToParquet(row_totals=(10, 20), raise_schema_error=True)
        with mock.patch.object(IO, '_x2p', stub):
            IO.convert_xz_to_parquet(
                self.xz_path, self.out_path, separator='\t',
                on_reset=lambda: resets.append(True),
            )
        self.assertEqual(resets, [True])


class TestPapyrusFileLabel(unittest.TestCase):
    """papyrus_file_label returns short progress-bar labels."""

    def test_known_files_map_to_their_file_type(self):
        cases = {
            '05.7_combined_set_without_stereochemistry.tsv.xz': '2D_papyrus',
            '05.7_combined_set_with_stereochemistry.tsv.xz': '3D_papyrus',
            '05.7_combined_set_protein_targets.tsv.xz': 'proteins',
            '05.7_combined_2D_moldescs_ECFP6.tsv.xz': '2D_fingerprint',
            '05.7_combined_3D_moldescs_E3FP.tsv.xz': '3D_fingerprint',
            '05.7_combined_2D_moldescs_CDDDs.tsv.xz': '2D_cddd',
            '05.7_combined_2D_moldescs_mordred2D.tsv.xz': '2D_mordred',
            '05.7_combined_2D_set_without_stereochemistry.sd.xz': '2D_structures',
            '05.7_combined_protdescs_ProDEC.tsv.xz': 'proteins_prodec',
        }
        for name, expected in cases.items():
            with self.subTest(name=name):
                self.assertEqual(IO.papyrus_file_label(name), expected)

    def test_unirep_is_one_label_under_both_spellings(self):
        # The file was renamed between releases.
        self.assertEqual(
            IO.papyrus_file_label('05.5_combined_prot_embeddings_unirep.tsv.xz'), 'proteins_unirep')
        self.assertEqual(
            IO.papyrus_file_label('05.7_combined_protdescs_unirep.tsv.xz'), 'proteins_unirep')

    def test_papyruspp_is_told_apart_from_the_2d_set_it_is_named_after(self):
        self.assertEqual(
            IO.papyrus_file_label('05.7++_combined_set_without_stereochemistry.tsv.xz'), 'papyrus++')

    def test_label_is_the_same_whatever_the_extension(self):
        for name in ('05.7_combined_set_without_stereochemistry.tsv.xz',
                     '05.7_combined_set_without_stereochemistry.tsv.parquet',
                     '05.7_combined_set_without_stereochemistry.tsv.gz'):
            with self.subTest(name=name):
                self.assertEqual(IO.papyrus_file_label(name), '2D_papyrus')

    def test_full_path_is_accepted(self):
        path = Path('/data/papyrus/2024.09.2/05.7_combined_set_protein_targets.tsv.xz')
        self.assertEqual(IO.papyrus_file_label(path), 'proteins')

    def test_unknown_file_keeps_its_name_less_prefix_and_extensions(self):
        self.assertEqual(
            IO.papyrus_file_label('05.7_combined_brand_new_thing.tsv.xz'),
            'combined_brand_new_thing')
        self.assertEqual(IO.papyrus_file_label('README.txt'), 'README')

    def test_default_bar_label_is_the_short_one(self):
        # A real class, as notebook_safe_ncols calls issubclass() on it
        captured = []

        class SpyTqdm(IO.tqdm):
            def __init__(self, *args, **kwargs):
                captured.append(kwargs.get('desc'))
                kwargs['file'] = io.StringIO()  # keep the test output clean
                super().__init__(*args, **kwargs)

        with tempfile.TemporaryDirectory() as d:
            xz_path = Path(d) / '05.7_combined_set_protein_targets.tsv.xz'
            with lzma.open(xz_path, 'wb') as fh:
                fh.write(pl.DataFrame({'target_id': ['P1']}).write_csv(separator='\t').encode())
            with mock.patch.object(IO, 'tqdm', SpyTqdm):
                IO.convert_xz_to_parquet(
                    xz_path, Path(d) / 'out.parquet', separator='\t', progress=True,
                )
        # A pandas fallback opens a second bar with the same label
        self.assertTrue(captured)
        self.assertEqual(set(captured), {'Converting proteins'})


class TestReplaceWithRetry(unittest.TestCase):
    """On Windows a new file may be held open briefly."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.root = Path(self._tmpdir.name)
        self.source = self.root / 'db.h5.sorting'
        self.target = self.root / 'db.h5'
        self.source.write_bytes(b'new')
        self.target.write_bytes(b'old')

    def test_replaces_the_target(self):
        IO.replace_with_retry(self.source, self.target)
        self.assertEqual(self.target.read_bytes(), b'new')
        self.assertFalse(self.source.exists())

    def test_does_not_wait_when_the_first_attempt_works(self):
        with mock.patch.object(IO.time, 'sleep') as mock_sleep:
            IO.replace_with_retry(self.source, self.target)
        mock_sleep.assert_not_called()

    def test_retries_until_whatever_holds_the_file_lets_go(self):
        attempts = []
        real_replace = Path.replace

        def flaky(self_path, target):
            attempts.append(target)
            if len(attempts) < 3:
                raise PermissionError(13, 'Access is denied')
            return real_replace(self_path, target)

        with (
            mock.patch.object(Path, 'replace', flaky),
            mock.patch.object(IO.time, 'sleep') as mock_sleep,
        ):
            IO.replace_with_retry(self.source, self.target, attempts=5, delay=0.01)
        self.assertEqual(len(attempts), 3)
        self.assertEqual(mock_sleep.call_count, 2)
        self.assertEqual(self.target.read_bytes(), b'new')

    def test_gives_up_with_a_message_naming_both_files(self):
        with (
            mock.patch.object(
                Path, 'replace', side_effect=PermissionError(13, 'Access is denied')),
            mock.patch.object(IO.time, 'sleep'),
        ):
            with self.assertRaises(PermissionError) as ctx:
                IO.replace_with_retry(self.source, self.target, attempts=3, delay=0)
        message = str(ctx.exception)
        self.assertIn(self.source.name, message)
        self.assertIn(self.target.name, message)
        self.assertIn('3 attempts', message)

    def test_keeps_the_original_error_as_the_cause(self):
        original = PermissionError(13, 'Access is denied')
        with (
            mock.patch.object(Path, 'replace', side_effect=original),
            mock.patch.object(IO.time, 'sleep'),
        ):
            with self.assertRaises(PermissionError) as ctx:
                IO.replace_with_retry(self.source, self.target, attempts=1)
        self.assertIs(ctx.exception.__cause__, original)

    def test_other_errors_are_not_retried(self):
        with mock.patch.object(IO.time, 'sleep') as mock_sleep:
            with self.assertRaises(FileNotFoundError):
                IO.replace_with_retry(self.root / 'absent', self.target)
        mock_sleep.assert_not_called()


class TestEveryProgressBarHasTheSameWidth(unittest.TestCase):
    """Every progress bar sets ncols=PBAR_NCOLS so bars line up."""

    @staticmethod
    def _bar_calls(path: Path):
        """Yield (lineno, call) for every tqdm()/trange() call in *path*."""
        import ast
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (
                func.id if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute)
                else None
            )
            if name in ('tqdm', 'trange'):
                yield node.lineno, node

    def test_every_bar_in_the_package_passes_ncols(self):
        package = Path(IO.__file__).parent.parent
        sources = sorted(package.rglob('*.py'))
        self.assertTrue(sources, 'no package sources found')
        missing = [
            f'{path.relative_to(package)}:{lineno}'
            for path in sources
            for lineno, call in self._bar_calls(path)
            if not any(kw.arg == 'ncols' for kw in call.keywords)
        ]
        self.assertEqual(missing, [], f'progress bars without ncols: {missing}')

    def test_the_conversion_functions_default_to_the_shared_width(self):
        import inspect
        for func in (IO.convert_xz_to_parquet, IO._convert_xz_to_parquet_pandas,
                     IO.convert_sd_to_parquet):
            with self.subTest(func=func.__name__):
                default = inspect.signature(func).parameters['ncols'].default
                self.assertEqual(default, IO.PBAR_NCOLS)

    def test_the_bar_is_as_wide_as_the_width_says(self):
        bar = IO.tqdm(total=2, desc='Converting proteins',
                      ncols=IO.PBAR_NCOLS, file=io.StringIO())
        try:
            bar.update(2)
            self.assertEqual(len(str(bar)), IO.PBAR_NCOLS)
        finally:
            bar.close()


class TestNaValuesByColumn(unittest.TestCase):
    """_na_values_by_column makes '' null in numeric columns only."""

    def test_returns_the_list_unchanged_when_it_already_covers_empty(self):
        na_values = ['', 'NA']
        result = IO._na_values_by_column(['a', 'b'], na_values, {'a': 'Int64'})
        self.assertIs(result, na_values)

    def test_returns_the_list_unchanged_without_a_non_text_column(self):
        na_values = ['NA']
        result = IO._na_values_by_column(['a', 'b'], na_values, {'a': 'string'})
        self.assertIs(result, na_values)

    def test_returns_the_list_unchanged_when_the_file_lacks_the_numeric_column(self):
        # A file may lack some schema columns
        na_values = ['NA']
        result = IO._na_values_by_column(['a'], na_values, {'missing': 'Int64'})
        self.assertIs(result, na_values)

    def test_adds_empty_to_non_text_columns_only(self):
        result = IO._na_values_by_column(
            ['text', 'count', 'flag', 'unlisted'], ['NA'],
            {'text': 'string', 'count': 'Int64', 'flag': 'boolean'},
        )
        # Every column is named, as keep_default_na=False
        self.assertEqual(sorted(result), ['count', 'flag', 'text', 'unlisted'])
        self.assertEqual(result['text'], ['NA'])
        self.assertEqual(result['unlisted'], ['NA'])
        self.assertEqual(result['count'], ['NA', ''])
        self.assertEqual(result['flag'], ['NA', ''])


class TestConvertSdToParquet(unittest.TestCase):
    """convert_sd_to_parquet splits each SD record into its CTAB block and
    ``> <TAG>`` properties by a plain text scan (no RDKit involved).
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def _write_sd_xz(self, name: str, mols: list) -> Path:
        path = Path(self._tmpdir.name) / name
        plain_path = path.with_suffix('')
        writer = Chem.SDWriter(str(plain_path))
        for mol in mols:
            writer.write(mol)
        writer.close()
        raw = plain_path.read_bytes()
        plain_path.unlink()
        with lzma.open(path, 'wb') as fh:
            fh.write(raw)
        return path

    def test_round_trip_preserves_ctab_and_sparse_properties(self):
        mols = []
        for i, smi in enumerate(['CCO', 'c1ccccc1', 'CC(=O)O']):
            mol = Chem.MolFromSmiles(smi)
            mol.SetProp('InChIKey', f'KEY{i}')
            if i == 1:
                mol.SetProp('extra', 'only-on-second-molecule')
            mols.append(mol)
        xz_path = self._write_sd_xz('mols.sd.xz', mols)
        out_path = Path(self._tmpdir.name) / 'mols.sd.parquet'

        IO.convert_sd_to_parquet(xz_path, out_path)

        table = pq.read_table(out_path)
        self.assertEqual(table.num_rows, 3)
        self.assertEqual(set(table.schema.names), {'InChIKey', 'extra', 'ctab'})
        self.assertIn('large_binary', str(table.schema.field('ctab').type))
        self.assertEqual(table.column('InChIKey').to_pylist(), ['KEY0', 'KEY1', 'KEY2'])
        self.assertEqual(
            table.column('extra').to_pylist(), [None, 'only-on-second-molecule', None],
        )
        for ctab, smi in zip(table.column('ctab').to_pylist(), ['CCO', 'c1ccccc1', 'CC(=O)O'], strict=True):
            rebuilt = Chem.MolFromMolBlock(ctab)
            self.assertEqual(Chem.MolToSmiles(rebuilt), Chem.CanonSmiles(smi))

    def test_empty_input_produces_empty_parquet_with_ctab_only_schema(self):
        xz_path = Path(self._tmpdir.name) / 'empty.sd.xz'
        with lzma.open(xz_path, 'wt') as fh:
            fh.write('')
        out_path = Path(self._tmpdir.name) / 'empty.sd.parquet'

        IO.convert_sd_to_parquet(xz_path, out_path)

        table = pq.read_table(out_path)
        self.assertEqual(table.num_rows, 0)
        self.assertEqual(table.schema.names, ['ctab'])

    def test_record_missing_trailing_delimiter_is_still_captured(self):
        xz_path = Path(self._tmpdir.name) / 'malformed.sd.xz'
        content = (
            'mol1\n     RDKit          2D\n\n'
            '  1  0  0  0  0  0  0  0  0  0999 V2000\n'
            '    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n'
            'M  END\n> <InChIKey>\nABCDEFGHIJKLMN-UHFFFAOYSA-N\n\n'
        )
        with lzma.open(xz_path, 'wt') as fh:
            fh.write(content)
        out_path = Path(self._tmpdir.name) / 'malformed.sd.parquet'

        IO.convert_sd_to_parquet(xz_path, out_path)

        table = pq.read_table(out_path)
        self.assertEqual(table.num_rows, 1)
        self.assertEqual(table.column('InChIKey').to_pylist(), ['ABCDEFGHIJKLMN-UHFFFAOYSA-N'])

    def test_on_progress_reports_chunk_sizes(self):
        mols = [Chem.MolFromSmiles('CCO') for _ in range(5)]
        xz_path = self._write_sd_xz('progress.sd.xz', mols)
        out_path = Path(self._tmpdir.name) / 'progress.sd.parquet'

        progress_calls: list[int] = []
        IO.convert_sd_to_parquet(xz_path, out_path, chunksize=2, on_progress=progress_calls.append)

        self.assertEqual(progress_calls, [2, 2, 1])

    def test_atomic_write_leaves_no_converting_temp_file(self):
        mols = [Chem.MolFromSmiles('CCO')]
        xz_path = self._write_sd_xz('atomic.sd.xz', mols)
        out_path = Path(self._tmpdir.name) / 'atomic.sd.parquet'

        IO.convert_sd_to_parquet(xz_path, out_path)

        leftovers = list(Path(self._tmpdir.name).glob('*.converting'))
        self.assertEqual(leftovers, [])
        self.assertTrue(out_path.is_file())


class TestDataTypeNameStringSchema(unittest.TestCase):
    """Regression test: every data_types.json Papyrus actually ships uses
    plain lowercase type-name strings (e.g. "float", "int"), never the
    TypeEncoder/__type__-hydrated form TypeDecoder produces. to_polars_dtype
    only recognised real Python type objects (str, float, numpy dtypes, ...)
    - a plain string like "float" matched neither _BUILTIN_TO_POLARS'
    type-object keys nor any numpy type, so it silently fell through to the
    `return pl.Utf8` default regardless of its actual meaning. This forced
    *every* schema-driven column (every Papyrus++ column, every descriptor
    column read via read_molecular_descriptors/read_protein_descriptors) to
    String on read, since data_types.json is quoted in that plain-string
    format for 100% of real Papyrus releases.
    """

    def test_string_type_names_map_to_correct_dtypes(self):
        self.assertEqual(IO.to_polars_dtype('str'), pl.Utf8)
        self.assertEqual(IO.to_polars_dtype('object'), pl.Utf8)
        self.assertEqual(IO.to_polars_dtype('float'), pl.Float64)
        self.assertEqual(IO.to_polars_dtype('int'), pl.Int64)
        self.assertEqual(IO.to_polars_dtype('bool'), pl.Boolean)

    def test_unrecognised_string_falls_back_to_utf8(self):
        self.assertEqual(IO.to_polars_dtype('some_unknown_type'), pl.Utf8)

    def test_unrecognised_type_object_falls_back_to_utf8(self):
        self.assertEqual(IO.to_polars_dtype(complex), pl.Utf8)

    def test_real_python_types_still_supported(self):
        # Must not regress the pre-existing type-object path (still used by
        # TypeDecoder-hydrated __type__ markers, and NumPy dtypes).
        import numpy as np
        self.assertEqual(IO.to_polars_dtype(float), pl.Float64)
        self.assertEqual(IO.to_polars_dtype(np.float32), pl.Float32)

    def test_to_polars_schema_maps_a_full_column_dict(self):
        schema = IO.to_polars_schema({
            'Activity_ID': 'str', 'pchembl_value_Mean': 'float', 'N': 'int',
        })
        self.assertEqual(schema, {
            'Activity_ID': pl.Utf8, 'pchembl_value_Mean': pl.Float64, 'N': pl.Int64,
        })


class TestLoadDataTypeSchemas(unittest.TestCase):
    """The schemas patch the data_types.json a release ships."""

    #: A release's data_types.json, with a truncated and a mistyped key
    SHIPPED = {
        'mold2':      {'connectivity': 'float', 'D001': 'int', 'D002': 'float',
                       'D900': 'int', 'D901': 'float'},
        'mordred_2D': {'ABC': 'float', 'nAcid': 'int', 'TopoPSA(NO': 'float'},
        'mordred_3D': {'InChIKey': 'object', 'ABC': 'int'},
    }

    def setUp(self):
        self._old_pystow_home = os.environ.get('PYSTOW_HOME')
        self._tmpdir = tempfile.TemporaryDirectory()
        IO._set_root_folder(self._tmpdir.name)
        IO._RELEASE_TYPES_CACHE.clear()

    def tearDown(self):
        IO._RELEASE_TYPES_CACHE.clear()
        self._tmpdir.cleanup()
        if self._old_pystow_home is None:
            os.environ.pop('PYSTOW_HOME', None)
        else:
            os.environ['PYSTOW_HOME'] = self._old_pystow_home

    def _module(self, version='2022.04.2', shipped=None):
        """Return a version module with *shipped* as its data_types.json."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pv = IO.PapyrusVersion(version=version)
        module = IO.papyrus_version_module(pv, root_folder=self._tmpdir.name)
        if shipped is not None:
            (Path(module.base) / 'data_types.json').write_text(
                json.dumps(shipped), encoding='utf-8',
            )
        return module

    def test_listed_sections_need_no_downloaded_file(self):
        # papyrus and proteins are fully listed by this project
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            schemas = IO.load_data_type_schemas(self._module())
        self.assertEqual(schemas['papyrus']['pchembl_value_Mean'], pl.Float64)
        self.assertEqual(schemas['papyrus']['Activity_ID'], pl.Utf8)
        self.assertEqual(schemas['proteins']['Length'], pl.UInt16)

    def test_descriptor_dtypes_come_from_the_release(self):
        # Many mordred and mold2 columns change dtype between releases.
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))
        self.assertEqual(s['mold2']['D900'], pl.Int64)
        self.assertEqual(s['mold2']['D901'], pl.Float64)
        self.assertEqual(s['mordred_2D']['ABC'], pl.Float64)
        self.assertEqual(s['mordred_3D']['ABC'], pl.Int64)

    def test_this_project_narrows_what_the_release_leaves_wide(self):
        # Counts within 0..255
        s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))
        self.assertEqual(s['mold2']['D001'], pl.UInt8)
        self.assertEqual(s['mordred_2D']['nAcid'], pl.UInt8)
        self.assertEqual(s['mordred_3D']['nAcid'], pl.UInt8)

    def test_a_fraction_is_kept_float_where_a_release_says_integer(self):
        # Some releases type these 'int' although they hold fractions.
        shipped = {'mordred_2D': {'MAXsssSiH': 'int', 'MINsssSiH': 'int', 'SsssSiH': 'int'}}
        s = IO.load_data_type_schemas(self._module(shipped=shipped))
        for col in ('MAXsssSiH', 'MINsssSiH', 'SsssSiH'):
            self.assertEqual(s['mordred_2D'][col], pl.Float64)

    def test_this_project_overrides_the_release(self):
        # SHIPPED types mold2's join key 'float'; it is text.
        s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))
        self.assertEqual(s['mold2']['connectivity'], pl.Utf8)

    def test_truncated_mordred_key_is_dropped(self):
        # 'TopoPSA(NO)' is shipped truncated as 'TopoPSA(NO'
        s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))
        self.assertNotIn('TopoPSA(NO', s['mordred_2D'])
        self.assertEqual(IO.data_type_section_default('mordred_2D'), pl.Float64)

    def test_missing_release_file_warns_and_leaves_the_default(self):
        with self.assertWarns(RuntimeWarning):
            s = IO.load_data_type_schemas(self._module())
        # Only the columns data_types.json lists are left.
        self.assertNotIn('ABC', s['mordred_2D'])
        self.assertEqual(s['mordred_2D']['nAcid'], pl.UInt8)
        self.assertEqual(IO.data_type_section_default('mordred_2D'), pl.Float64)

    def test_version_argument_locates_the_release_folder(self):
        self._module(version='2022.04.2', shipped=self.SHIPPED)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            s = IO.load_data_type_schemas(version='2022.04.2')
        self.assertEqual(s['mold2']['D900'], pl.Int64)

    def test_accepts_a_papyrusversion_object(self):
        # As passed by download_papyrus
        self._module(version='2022.11.4', shipped=self.SHIPPED)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pv = IO.PapyrusVersion(version='2022.11.4')
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            s = IO.load_data_type_schemas(version=pv)
        self.assertEqual(s['mordred_2D']['ABC'], pl.Float64)

    def test_old_format_version_key_resolves_too(self):
        # '05.6' is the old name of 2022.11.4
        self._module(version='05.6', shipped=self.SHIPPED)
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            s = IO.load_data_type_schemas(version='05.6')
        self.assertEqual(s['mold2']['D900'], pl.Int64)

    def test_fills_gaps_the_released_schemas_leave(self):
        # Columns no release types
        s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))
        self.assertEqual(s['CDDD']['connectivity'], pl.Utf8)      # absent from the shipped CDDD section
        self.assertEqual(s['E3FP']['InChIKey'], pl.Utf8)
        self.assertEqual(s['unirep']['target_id'], pl.Utf8)       # shipped section keys it TARGET_NAME

    def test_proteins_section_is_complete_though_never_shipped(self):
        s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))['proteins']
        self.assertEqual(s['target_id'], pl.Utf8)
        self.assertEqual(s['Length'], pl.UInt16)
        self.assertEqual(s['Sequence'], pl.Utf8)

    def test_narrow_sections_are_enumerated_in_full(self):
        # reader.py passes 'papyrus' to the Polars scan, so it must be complete
        s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))
        self.assertEqual(len(s['papyrus']), 32)
        for col in ('TID', 'doc_id', 'Year', 'all_doc_ids', 'all_years'):
            self.assertIn(col, s['papyrus'])
        # Some files write the year as '2011.0'; it is still a whole number.
        self.assertEqual(s['papyrus']['Year'], pl.UInt16)
        self.assertEqual(s['papyrus']['pchembl_value_N'], pl.UInt16)
        # These hold semicolon-joined values such as '0;0;1;0'.
        for col in ('type_IC50', 'type_EC50', 'type_KD', 'type_Ki'):
            self.assertEqual(s['papyrus'][col], pl.Utf8)

    def test_wide_sections_collapse_to_a_section_default(self):
        # A section whose columns share one dtype lists only its exceptions.
        s = IO.load_data_type_schemas(self._module(shipped=self.SHIPPED))
        self.assertEqual(list(s['ECFP6']), ['connectivity'])
        self.assertEqual(list(s['prodec']), ['target_id'])
        self.assertEqual(IO.data_type_section_default('ECFP6'), pl.UInt8)
        self.assertEqual(IO.data_type_section_default('prodec'), pl.Float64)

    def test_fingerprint_bits_are_narrowed_to_uint8(self):
        # Papyrus declares all 2048 bits as 'int', but they are 0 or 1.
        self.assertEqual(IO.data_type_section_default('E3FP'), pl.UInt8)

    def test_unknown_release_warns(self):
        with self.assertWarns(RuntimeWarning):
            schemas = IO.load_data_type_schemas(version='2099.01.1')
        self.assertEqual(schemas['papyrus']['Activity_ID'], pl.Utf8)

    def test_section_default_is_none_for_unknown_section(self):
        self.assertIsNone(IO.data_type_section_default('not_a_section'))

    def test_papyrus_names_the_columns_worth_a_dictionary(self):
        columns = IO.data_type_section_dictionary('papyrus')
        self.assertIsNotNone(columns)
        # Few distinct values
        for col in ('Quality', 'relation', 'Year', 'source'):
            self.assertIn(col, columns)
        # Nearly unique per row
        self.assertNotIn('Activity_ID', columns)
        # Structures are added per file type
        self.assertNotIn('SMILES', columns)

    def test_sections_without_a_measured_list_choose_per_column(self):
        for section in ('mordred_2D', 'CDDD', 'unirep', 'not_a_section'):
            self.assertIsNone(IO.data_type_section_dictionary(section))

    def test_dictionary_columns_are_a_copy(self):
        first = IO.data_type_section_dictionary('papyrus')
        first.append('mutated')
        self.assertNotIn('mutated', IO.data_type_section_dictionary('papyrus'))

    def test_every_dictionary_column_is_a_papyrus_column(self):
        # A typo would silently lose the encoding
        schema = IO.load_data_type_schemas()['papyrus']
        for col in IO.data_type_section_dictionary('papyrus'):
            self.assertIn(col, schema)

    def test_the_repo_file_stays_a_patch(self):
        # It corrects the released schemas, not restates them.
        self.assertLess(IO._DATA_TYPES_FILE.stat().st_size, 32 * 1024)


class TestTypeEncoderDecoder(unittest.TestCase):

    def test_roundtrip_builtin_types(self):
        encoded = json.dumps({'a': int, 'b': str, 'c': float, 'd': bool}, cls=IO.TypeEncoder)
        decoded = json.loads(encoded, cls=IO.TypeDecoder)
        self.assertIs(decoded['a'], int)
        self.assertIs(decoded['b'], str)
        self.assertIs(decoded['c'], float)
        self.assertIs(decoded['d'], bool)

    def test_roundtrip_non_builtin_type(self):
        import numpy as np
        encoded = json.dumps({'t': np.float64}, cls=IO.TypeEncoder)
        decoded = json.loads(encoded, cls=IO.TypeDecoder)
        self.assertIs(decoded['t'], np.float64)

    def test_encoder_rejects_non_type_non_serializable(self):
        with self.assertRaises(TypeError):
            json.dumps({'a': object()}, cls=IO.TypeEncoder)

    def test_decoder_passes_through_plain_objects(self):
        decoded = json.loads('{"a": 1, "b": "text"}', cls=IO.TypeDecoder)
        self.assertEqual(decoded, {'a': 1, 'b': 'text'})


class TestJsonFileHelpers(unittest.TestCase):

    def test_write_then_read_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'data.json'
            IO.write_jsonfile({'x': 1, 'y': [1, 2, 3]}, path)
            result = IO.read_jsonfile(path)
            self.assertEqual(result, {'x': 1, 'y': [1, 2, 3]})

    def test_read_missing_file_returns_empty_dict(self):
        result = IO.read_jsonfile('/no/such/file.json')
        self.assertEqual(result, {})


class TestSha256(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.filepath = Path(self._tmpdir.name) / 'data.bin'
        with open(self.filepath, 'wb') as fh:
            fh.write(b'hello world')
        # Precomputed with hashlib directly.
        self.expected_hash = ('b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380'
                              'ee9088f7ace2efcde9')

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_sha256sum(self):
        self.assertEqual(IO.sha256sum(self.filepath), self.expected_hash)

    def test_sha256sum_with_small_blocksize(self):
        # Must not depend on the block size used to read the file.
        self.assertEqual(IO.sha256sum(self.filepath, blocksize=4), self.expected_hash)

    def test_assert_sha256sum_match(self):
        self.assertTrue(IO.assert_sha256sum(self.filepath, self.expected_hash))

    def test_assert_sha256sum_mismatch(self):
        self.assertFalse(IO.assert_sha256sum(self.filepath, 'a' * 64))

    def test_assert_sha256sum_invalid_length_raises(self):
        with self.assertRaises(ValueError):
            IO.assert_sha256sum(self.filepath, 'too_short')


class TestLocateFile(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.dirpath = Path(self._tmpdir.name)
        for name in ('05.4_combined_set.tsv', '05.4_combined_set.tsv:ZoneIdentifier', 'other.tsv'):
            (self.dirpath / name).open('w').close()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_locate_matching_file(self):
        result = IO.locate_file(self.dirpath, r'\d+\.\d+_combined_set\.tsv.*')
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], Path)
        self.assertEqual(result[0].name, '05.4_combined_set.tsv')

    def test_zone_identifier_files_are_ignored(self):
        result = IO.locate_file(self.dirpath, r'.*')
        self.assertTrue(all(not f.name.endswith(':ZoneIdentifier') for f in result))

    def test_no_match_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            IO.locate_file(self.dirpath, r'no_such_pattern')

    def test_missing_directory_raises(self):
        with self.assertRaises(NotADirectoryError):
            IO.locate_file('/no/such/directory', r'.*')


class TestDiskSpace(unittest.TestCase):

    def test_get_disk_space_positive(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertGreater(IO.get_disk_space(d), 0)

    def test_enough_disk_space_true_for_tiny_requirement(self):
        # Faked: on a nearly full disk even a tiny request is refused.
        usage = shutil._ntuple_diskusage(total=1000, used=100, free=900)
        with mock.patch.object(IO.shutil, 'disk_usage', return_value=usage):
            self.assertTrue(IO.enough_disk_space('ignored', required=1))

    def test_enough_disk_space_false_for_huge_requirement(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(IO.enough_disk_space(d, required=10 ** 18))

    def test_enough_disk_space_false_when_only_the_margin_would_be_left(self):
        usage = shutil._ntuple_diskusage(total=1000, used=850, free=150)
        with mock.patch.object(IO.shutil, 'disk_usage', return_value=usage):
            # 150 free - 60 needed = 90, under the 10% of 1000 kept spare.
            self.assertFalse(IO.enough_disk_space('ignored', required=60))


class TestHttpSessionHelpers(unittest.TestCase):

    def test_get_user_agent_returns_string(self):
        self.assertIsInstance(IO.get_user_agent(), str)

    def test_get_user_agent_default_is_identifiable(self):
        from src.papyrus_scripts import __version__
        ua = IO.get_user_agent()
        self.assertIn('papyrus-scripts/', ua)
        self.assertIn(__version__, ua)

    def test_get_user_agent_randomize_returns_browser_like_string(self):
        with mock.patch.object(IO, '_user_agent_factory', mock.Mock(random='Mozilla/5.0 fake')):
            self.assertEqual(IO.get_user_agent(randomize=True), 'Mozilla/5.0 fake')

    def test_get_user_agent_falls_back_on_exception(self):
        with mock.patch.object(IO, '_user_agent_factory', None), \
             mock.patch('fake_useragent.UserAgent', side_effect=RuntimeError):
            self.assertEqual(IO.get_user_agent(randomize=True), IO._FALLBACK_USER_AGENT)

    def test_new_session_has_identifiable_user_agent_and_retry_adapters(self):
        session = IO.new_session(retries=2)
        self.assertIn('User-Agent', session.headers)
        self.assertIn('papyrus-scripts/', session.headers['User-Agent'])
        self.assertIsNotNone(session.get_adapter('https://example.org'))
        self.assertIsNotNone(session.get_adapter('http://example.org'))

    @staticmethod
    def _prepared_request(headers=None):
        return IO.requests.Request('GET', 'https://example.org', headers=headers or {}).prepare()

    def test_new_session_retries_blocked_response_with_randomised_ua(self):
        session = IO.new_session(retries=2)
        blocked = mock.Mock(spec=IO.requests.Response)
        blocked.status_code = 403
        blocked.request = self._prepared_request()
        blocked.history = []
        unblocked = mock.Mock(spec=IO.requests.Response)
        unblocked.ok = True
        unblocked.history = []
        with mock.patch.object(session, 'send', return_value=unblocked) as mock_send, \
             mock.patch.object(IO, 'get_user_agent', return_value='Mozilla/5.0 fake'):
            result = session.hooks['response'][0](blocked)
        mock_send.assert_called_once()
        retry_request = mock_send.call_args[0][0]
        self.assertEqual(retry_request.headers['User-Agent'], 'Mozilla/5.0 fake')
        self.assertEqual(retry_request.headers['X-Papyrus-UA-Retried'], '1')
        self.assertIs(result, unblocked)
        self.assertEqual(session.headers['User-Agent'], 'Mozilla/5.0 fake')

    def test_new_session_does_not_retry_already_retried_request(self):
        session = IO.new_session(retries=2)
        blocked = mock.Mock(spec=IO.requests.Response)
        blocked.status_code = 403
        blocked.request = self._prepared_request(headers={'X-Papyrus-UA-Retried': '1'})
        with mock.patch.object(session, 'send') as mock_send:
            result = session.hooks['response'][0](blocked)
        mock_send.assert_not_called()
        self.assertIs(result, blocked)


class TestGetPapyrusLinksAndAliases(unittest.TestCase):
    """get_papyrus_links/get_papyrus_aliases read/write the real package-shipped
    links.json/aliases.json - back them up and restore them so a test never
    leaves the repo's shipped data mutated.
    """

    def setUp(self):
        self._links_path = Path(IO.__file__).parent / 'links.json'
        self._aliases_path = Path(IO.__file__).parent / 'aliases.json'
        self._links_bytes = self._links_path.read_bytes()
        self._aliases_bytes = self._aliases_path.read_bytes()

    def tearDown(self):
        self._links_path.write_bytes(self._links_bytes)
        self._aliases_path.write_bytes(self._aliases_bytes)

    def test_get_papyrus_links_offline_skips_network(self):
        with mock.patch.object(IO, 'new_session') as mock_new_session:
            result = IO.get_papyrus_links(offline=True)
        mock_new_session.assert_not_called()
        self.assertIsInstance(result, dict)

    def test_get_papyrus_links_online_refreshes_cache(self):
        response = mock.MagicMock()
        response.text = json.dumps({'fake': 'data'})
        with mock.patch.object(IO, 'new_session') as mock_new_session:
            mock_new_session.return_value.get.return_value = response
            result = IO.get_papyrus_links(offline=False)
        self.assertEqual(result, {'fake': 'data'})
        self.assertEqual(self._links_path.read_text(), response.text)

    def test_get_papyrus_links_online_write_failure_leaves_cache_untouched(self):
        response = mock.MagicMock()
        response.text = json.dumps({'fake': 'data'})
        original = self._links_path.read_text()
        with (
            mock.patch.object(IO, 'new_session') as mock_new_session,
            mock.patch.object(IO.Path, 'write_text', side_effect=OSError('disk full')),
        ):
            mock_new_session.return_value.get.return_value = response
            with self.assertRaises(OSError):
                IO.get_papyrus_links(offline=False)
        self.assertEqual(self._links_path.read_text(), original)

    def test_get_papyrus_links_online_falls_back_on_request_error(self):
        import requests
        with mock.patch.object(IO, 'new_session') as mock_new_session:
            mock_new_session.return_value.get.side_effect = requests.exceptions.RequestException
            result = IO.get_papyrus_links(offline=False)
        self.assertIsInstance(result, dict)

    def test_get_papyrus_aliases_offline_skips_network(self):
        with mock.patch.object(IO, 'new_session') as mock_new_session:
            result = IO.get_papyrus_aliases(offline=True)
        mock_new_session.assert_not_called()
        self.assertIsInstance(result, pd.DataFrame)

    def test_get_papyrus_aliases_online_falls_back_on_request_error(self):
        import requests
        with mock.patch.object(IO, 'new_session') as mock_new_session:
            mock_new_session.return_value.get.side_effect = requests.exceptions.RequestException
            result = IO.get_papyrus_aliases(offline=False)
        self.assertIsInstance(result, pd.DataFrame)

    def test_get_papyrus_aliases_online_refreshes_cache(self):
        # Reuse the real shipped file's own content as the mocked response
        # body, so it stays valid orient='split' JSON matching the real schema.
        response = mock.MagicMock()
        response.text = self._aliases_bytes.decode()
        with mock.patch.object(IO, 'new_session') as mock_new_session:
            mock_new_session.return_value.get.return_value = response
            result = IO.get_papyrus_aliases(offline=False)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(self._aliases_path.read_text(), response.text)


class TestVersionFileTypes(unittest.TestCase):
    """Against the real (offline) links.json shipped with the package."""

    def test_lists_the_file_types_a_release_ships(self):
        shipped = IO.version_file_types('2024.09.2')
        self.assertIn('proteins_prodec', shipped)
        self.assertIn('2D_papyrus', shipped)

    def test_prodec_is_absent_from_releases_that_predate_it(self):
        for version in ('2022.04.2', '2022.08.3'):
            with self.subTest(version=version):
                self.assertNotIn('proteins_prodec', IO.version_file_types(version))

    def test_accepts_a_papyrus_version_object(self):
        pv = IO.PapyrusVersion(version='2024.09.2')
        self.assertEqual(IO.version_file_types(pv), IO.version_file_types('2024.09.2'))

    def test_old_format_key_resolves_to_the_same_release(self):
        self.assertEqual(IO.version_file_types('05.7'), IO.version_file_types('2024.09.2'))

    def test_notice_fields_are_not_reported_as_files(self):
        links = {'2024.09.2': {'__deprecated__': 'gone', 'proteins': {}}}
        with mock.patch.object(IO, 'get_papyrus_links', return_value=links):
            self.assertEqual(IO.version_file_types('2024.09.2'), frozenset({'proteins'}))

    def test_unknown_release_yields_none_rather_than_an_empty_set(self):
        # Unknown is not the same as a release that ships nothing.
        with mock.patch.object(IO, 'get_papyrus_links', return_value={}):
            self.assertIsNone(IO.version_file_types('2024.09.2'))

    def test_unreadable_links_file_yields_none(self):
        with mock.patch.object(IO, 'get_papyrus_links', side_effect=OSError):
            self.assertIsNone(IO.version_file_types('2024.09.2'))

    def test_offline_by_default(self):
        with mock.patch.object(IO, 'new_session') as mock_new_session:
            IO.version_file_types('2024.09.2')
        mock_new_session.assert_not_called()


class TestPapyrusVersion(unittest.TestCase):
    """These rely on the real (offline) aliases.json shipped with the package.

    Current released versions (old format -> alias.revision):
    05.4 -> 2022.04.2, 05.5 -> 2022.08.3, 05.6 -> 2022.11.4, 05.7 -> 2024.09.2
    (05.7/2024.09.2 is the only one with `pickett=True` and is the latest).
    """

    def test_resolve_by_old_format_version(self):
        v = IO.PapyrusVersion(version='05.4')
        self.assertEqual(v.version_old_fmt, '05.4')
        self.assertEqual(v.version, '2022.04.2')

    def test_resolve_by_new_format_alias(self):
        # No revision given: falls back to the latest (here: only) revision
        # for that alias.
        v = IO.PapyrusVersion(version='2022.04')
        self.assertEqual(v.version_old_fmt, '05.4')

    def test_resolve_by_old_format_version_does_not_warn(self):
        # An old-format string maps to exactly one revision: no warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            IO.PapyrusVersion(version='05.4')
        self.assertEqual(caught, [])

    def test_resolve_by_new_format_alias_does_not_warn_when_unambiguous(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            v = IO.PapyrusVersion(version='2022.04')
        self.assertEqual(v.version_old_fmt, '05.4')
        self.assertEqual(caught, [])

    def test_resolve_by_alias_warns_when_multiple_revisions_exist(self):
        # Simulate a genuinely ambiguous alias (two known revisions) - not
        # something the shipped aliases.json contains today, but the warning
        # exists for when it eventually does.
        original = IO.PapyrusVersion.aliases
        extra = original.iloc[[0]].copy()
        extra['revision'] = '99'
        IO.PapyrusVersion.aliases = pd.concat([original, extra], ignore_index=True)
        try:
            alias = original.iloc[0]['alias']
            with self.assertWarns(UserWarning):
                IO.PapyrusVersion(version=alias)
        finally:
            IO.PapyrusVersion.aliases = original

    def test_resolve_latest(self):
        v = IO.PapyrusVersion(version='latest')
        # 'latest' must resolve to the alphabetically/numerically greatest alias
        # combined with its greatest revision.
        aliases = IO.PapyrusVersion.aliases
        latest_alias = aliases['alias'].max()
        latest_rev = aliases[aliases['alias'] == latest_alias]['revision'].max()
        self.assertEqual(v.version, f'{latest_alias}.{latest_rev}')

    def test_resolve_by_chembl_version(self):
        v = IO.PapyrusVersion(chembl_version=29)
        self.assertEqual(v.version_old_fmt, '05.4')

    def test_resolve_by_multiple_source_flags(self):
        # Only one version includes both chembl and pickett data (05.7/2024.09.2).
        # Non-version/alias/revision flags are only exposed via `.params`, not as
        # direct attributes.
        v = IO.PapyrusVersion(chembl=True, pickett=True)
        self.assertTrue(v.params['pickett'])
        self.assertTrue(v.params['chembl'])
        self.assertEqual(v.version_old_fmt, '05.7')

    def test_unknown_version_raises(self):
        with self.assertRaises(ValueError):
            IO.PapyrusVersion(version='not_a_real_version')

    def test_ambiguous_query_raises(self):
        with self.assertRaises(ValueError):
            IO.PapyrusVersion()

    def test_repr(self):
        v = IO.PapyrusVersion(version='05.4')
        self.assertEqual(v.version_old_fmt, '05.4')
        self.assertIn('2022.04.2', repr(v))

    def test_str_is_just_the_version_number(self):
        # Regression test: PapyrusVersion had no __str__, so any f-string/
        # str() use (progress bar labels, warnings, confirmation prompts)
        # fell back to __repr__'s "<PapyrusVersion version=...>" instead of
        # a clean, user-facing version string.
        v = IO.PapyrusVersion(version='05.4')
        self.assertEqual(str(v), '2022.04.2')

    def test_three_part_version_with_known_revision_resolves(self):
        v = IO.PapyrusVersion(version='2022.11.4')
        self.assertEqual(v.version, '2022.11.4')

    def test_three_part_version_with_out_of_range_revision_raises(self):
        # Regression test: the guard used to compare revisions as plain
        # strings ('4' < '130' is False lexicographically, since '4' > '1'),
        # so an out-of-range revision like 130 for alias 2022.11 (max
        # revision 4) was silently accepted instead of raising.
        with self.assertRaises(ValueError) as ctx:
            IO.PapyrusVersion(version='2022.11.130')
        self.assertIn('130', str(ctx.exception))
        self.assertIn('4', str(ctx.exception))

    def test_three_part_version_with_next_revision_raises(self):
        # Smaller, more realistic out-of-range case than the 130 example.
        with self.assertRaises(ValueError):
            IO.PapyrusVersion(version='2022.11.5')

    def test_double_digit_revision_compared_numerically_not_lexicographically(self):
        # Revisions must compare numerically ('10' > '9')
        original = IO.PapyrusVersion.aliases
        alias = original.iloc[0]['alias']
        extra = original.iloc[[0]].copy()
        extra['revision'] = '10'
        patched = pd.concat([original, extra], ignore_index=True)
        IO.PapyrusVersion.aliases = patched
        try:
            # Resolving by alias alone (no revision) should pick '10', not '9'.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                v = IO.PapyrusVersion(version=alias)
            self.assertEqual(v.revision, '10')

            # The 3-part fallback path should accept revision 10 (not reject
            # it as out-of-range) and still reject revision 11.
            v10 = IO.PapyrusVersion(version=f'{alias}.10')
            self.assertEqual(v10.revision, '10')
            with self.assertRaises(ValueError):
                IO.PapyrusVersion(version=f'{alias}.11')

            # is_latest must also treat '10' as greater than '9'.
            if alias == patched['alias'].max():
                self.assertTrue(v10.is_latest)
        finally:
            IO.PapyrusVersion.aliases = original

    def test_resolve_latest_picks_numerically_greatest_revision(self):
        # Regression test: 'latest' resolution used revision.max() on the
        # string column for the winning alias; a double-digit revision (e.g.
        # '10') must beat a single-digit one (e.g. '9'), not lose to it
        # lexicographically.
        original = IO.PapyrusVersion.aliases
        latest_alias = original['alias'].max()
        latest_row = original[original['alias'] == latest_alias].iloc[[0]].copy()
        extra = latest_row.copy()
        extra['revision'] = '10'
        patched = pd.concat([original, extra], ignore_index=True)
        IO.PapyrusVersion.aliases = patched
        try:
            v = IO.PapyrusVersion(version='latest')
            self.assertEqual(v.revision, '10')
        finally:
            IO.PapyrusVersion.aliases = original

    def test_revision_in_both_version_string_and_kwarg_raises(self):
        with self.assertRaises(ValueError) as ctx:
            IO.PapyrusVersion(version='2022.11.4', revision='4')
        self.assertIn('too many times', str(ctx.exception))

    def test_alias_with_explicit_revision_kwarg_resolves(self):
        v = IO.PapyrusVersion(version='2022.11', revision='4')
        self.assertEqual(v.version, '2022.11.4')

    def test_three_part_version_below_known_revision_resolves_via_fallback(self):
        # aliases.json stores only the latest revision (2022.11.4) for this
        # alias; an older revision must still resolve, via the fallback that
        # takes that row and overrides its revision.
        v = IO.PapyrusVersion(version='2022.11.2')
        self.assertEqual(v.version, '2022.11.2')

    def test_unknown_three_part_version_raises_no_match(self):
        with self.assertRaises(ValueError) as ctx:
            IO.PapyrusVersion(version='9999.99.1')
        self.assertIn('No Papyrus version matches', str(ctx.exception))

    def test_get_versions_returns_annotated_dataframe(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'papyrus').mkdir()
            with open(Path(d) / 'papyrus' / 'versions.json', 'w') as fh:
                json.dump(['05.4'], fh)
            df = IO.PapyrusVersion.get_versions(root_folder=d)
        self.assertIn('downloaded', df.columns)
        downloaded_row = df[df['version'] == '2022.04']
        self.assertTrue(downloaded_row['downloaded'].iloc[0])
        other_row = df[df['version'] == '2022.08']
        self.assertFalse(other_row['downloaded'].iloc[0])

    def test_is_downloaded(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'papyrus').mkdir()
            with open(Path(d) / 'papyrus' / 'versions.json', 'w') as fh:
                json.dump(['05.4'], fh)
            self.assertTrue(IO.PapyrusVersion(version='05.4').is_downloaded(root_folder=d))
            self.assertFalse(IO.PapyrusVersion(version='2022.08.3').is_downloaded(root_folder=d))

    def test_eq_with_string(self):
        v = IO.PapyrusVersion(version='05.4')
        self.assertEqual(v, '2022.04.2')

    def test_eq_with_unrelated_type_not_implemented(self):
        v = IO.PapyrusVersion(version='05.4')
        self.assertNotEqual(v, 42)

    def test_hash_matches_version_string_hash(self):
        v = IO.PapyrusVersion(version='05.4')
        self.assertEqual(hash(v), hash('2022.04.2'))


class TestProcessDataVersion(unittest.TestCase):
    """process_data_version reads pystow's home directory, so PYSTOW_HOME is
    redirected to a throwaway tmp dir for the duration of each test.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._old_pystow_home = os.environ.get('PYSTOW_HOME')
        (Path(self._tmpdir.name) / 'papyrus').mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if self._old_pystow_home is None:
            os.environ.pop('PYSTOW_HOME', None)
        else:
            os.environ['PYSTOW_HOME'] = self._old_pystow_home
        self._tmpdir.cleanup()

    def _write_downloaded_versions(self, versions):
        path = Path(self._tmpdir.name) / 'papyrus' / 'versions.json'
        with open(path, 'w') as fh:
            json.dump(versions, fh)

    def test_no_downloaded_data_raises_io_error(self):
        with self.assertRaises(IOError):
            IO.process_data_version('05.4', root_folder=self._tmpdir.name)

    def test_downloaded_version_resolves(self):
        self._write_downloaded_versions(['05.4', '05.5'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            v = IO.process_data_version('05.4', root_folder=self._tmpdir.name)
        self.assertEqual(v.version_old_fmt, '05.4')

    def test_not_downloaded_version_raises(self):
        self._write_downloaded_versions(['05.4', '05.5'])
        with self.assertRaises(ValueError):
            IO.process_data_version('05.6', root_folder=self._tmpdir.name)

    def test_is_local_version_available(self):
        self._write_downloaded_versions(['05.4'])
        self.assertTrue(IO.is_local_version_available('05.4', root_folder=self._tmpdir.name))
        self.assertFalse(IO.is_local_version_available('05.6', root_folder=self._tmpdir.name))

    def test_latest_falls_back_to_locally_downloaded_latest(self):
        # 'latest' must resolve against the downloaded versions
        self._write_downloaded_versions(['05.4', '05.5'])  # 05.7 is the true latest release
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            v = IO.process_data_version('latest', root_folder=self._tmpdir.name)
        self.assertEqual(v.version_old_fmt, '05.5')

    def test_is_local_version_available_false_on_invalid_version(self):
        # An unresolvable version is reported as unavailable
        self.assertFalse(
            IO.is_local_version_available('not_a_real_version', root_folder=self._tmpdir.name),
        )

    def test_get_latest_downloaded_version_raises_when_none_downloaded(self):
        with self.assertRaises(IOError):
            IO.get_latest_downloaded_version(root_folder=self._tmpdir.name)

    def test_get_latest_downloaded_version_returns_newest(self):
        self._write_downloaded_versions(['05.4', '05.5'])
        v = IO.get_latest_downloaded_version(root_folder=self._tmpdir.name)
        self.assertEqual(v.version_old_fmt, '05.5')

    def test_set_root_folder_none_unsets_env_var(self):
        os.environ['PYSTOW_HOME'] = self._tmpdir.name
        IO._set_root_folder(None)
        self.assertNotIn('PYSTOW_HOME', os.environ)

    def test_get_downloaded_versions_creates_no_directories(self):
        # A read-only query must not create the data directory
        empty = tempfile.TemporaryDirectory()
        self.addCleanup(empty.cleanup)
        self.assertEqual(IO.get_downloaded_versions(root_folder=empty.name), [])
        self.assertEqual(list(Path(empty.name).iterdir()), [])


class TestOnlineVersions(unittest.TestCase):

    def test_get_online_versions_sorted_oldest_first(self):
        fake_links = {'05.5': {}, '05.4': {}}
        with mock.patch.object(IO, 'get_papyrus_links', return_value=fake_links):
            versions = IO.get_online_versions()
        self.assertEqual([v.version_old_fmt for v in versions], ['05.4', '05.5'])

    def test_get_latest_online_version(self):
        fake_links = {'05.5': {}, '05.4': {}}
        with mock.patch.object(IO, 'get_papyrus_links', return_value=fake_links):
            latest = IO.get_latest_online_version()
        self.assertEqual(latest.version_old_fmt, '05.5')


class TestGetNumRowsInFile(unittest.TestCase):
    """get_num_rows_in_file reads pystow's home directory, so PYSTOW_HOME is
    redirected to a throwaway tmp dir for the duration of each test.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._old_pystow_home = os.environ.get('PYSTOW_HOME')
        self._version_dir = Path(self._tmpdir.name) / 'papyrus' / '05.4'
        self._version_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if self._old_pystow_home is None:
            os.environ.pop('PYSTOW_HOME', None)
        else:
            os.environ['PYSTOW_HOME'] = self._old_pystow_home
        self._tmpdir.cleanup()

    def _write_data_size(self, sizes):
        path = self._version_dir / 'data_size.json'
        with open(path, 'w') as fh:
            json.dump(sizes, fh)

    def test_bioactivities_plusplus_canonical_key(self):
        self._write_data_size({'papyrus_++': 42})
        n = IO.get_num_rows_in_file(
            'bioactivities', is3D=False, version='05.4', plusplus=True,
            root_folder=self._tmpdir.name,
        )
        self.assertEqual(n, 42)

    def test_bioactivities_plusplus_legacy_key(self):
        self._write_data_size({'papyrus++': 42})
        n = IO.get_num_rows_in_file(
            'bioactivities', is3D=False, version='05.4', plusplus=True,
            root_folder=self._tmpdir.name,
        )
        self.assertEqual(n, 42)

    def test_bioactivities_plusplus_missing_key_raises(self):
        # Regression test: this branch used to silently return None via
        # sizes.get('papyrus_++', sizes.get('papyrus++')) when both keys
        # were absent, unlike every other branch in this function, which
        # uses direct indexing and raises a clear KeyError on a missing key.
        self._write_data_size({'papyrus_2D': 10})
        with self.assertRaises(KeyError):
            IO.get_num_rows_in_file(
                'bioactivities', is3D=False, version='05.4', plusplus=True,
                root_folder=self._tmpdir.name,
            )

    def test_root_folder_is_actually_used(self):
        # get_num_rows_in_file must honour root_folder
        self._write_data_size({'papyrus_2D': 7})
        n = IO.get_num_rows_in_file(
            'bioactivities', is3D=False, version='05.4', plusplus=False,
            root_folder=self._tmpdir.name,
        )
        self.assertEqual(n, 7)

    def test_structures_and_descriptors_respect_root_folder(self):
        self._write_data_size({
            'structures_2D': 5, 'structures_3D': 6,
            'mold2': 8, 'cddd': 9, 'ECFP6': 11, 'E3FP': 12,
            'mordred_2D': 13, 'mordred_3D': 14,
        })
        self.assertEqual(
            IO.get_num_rows_in_file('structures', is3D=False, version='05.4',
                                     root_folder=self._tmpdir.name),
            5,
        )
        self.assertEqual(
            IO.get_num_rows_in_file('descriptors', is3D=False, version='05.4',
                                     descriptor_name='mold2', root_folder=self._tmpdir.name),
            8,
        )

    def test_invalid_filetype_raises(self):
        with self.assertRaises(ValueError):
            IO.get_num_rows_in_file('bogus', is3D=False, version='05.4', root_folder=self._tmpdir.name)

    def test_invalid_descriptor_name_raises(self):
        with self.assertRaises(ValueError):
            IO.get_num_rows_in_file('descriptors', is3D=False, descriptor_name='bogus',
                                     version='05.4', root_folder=self._tmpdir.name)


class TestGetDownloadedPapyrusFiles(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._old_pystow_home = os.environ.get('PYSTOW_HOME')
        (Path(self._tmpdir.name) / 'papyrus').mkdir(parents=True, exist_ok=True)
        with open(Path(self._tmpdir.name) / 'papyrus' / 'versions.json', 'w') as fh:
            json.dump(['05.4'], fh)

    def tearDown(self):
        if self._old_pystow_home is None:
            os.environ.pop('PYSTOW_HOME', None)
        else:
            os.environ['PYSTOW_HOME'] = self._old_pystow_home
        self._tmpdir.cleanup()

    def test_lists_tracked_files_with_downloaded_status(self):
        fake_links = {
            '05.4': {
                'papyrus++': {'name': 'papyruspp.tsv.xz'},
                '2D_structures': {'name': 'structures2d.sd.xz'},
                'untracked_type': {'name': 'ignored.xz'},
            },
        }
        version_dir = Path(self._tmpdir.name) / 'papyrus' / '05.4'
        version_dir.mkdir(parents=True, exist_ok=True)
        (version_dir / 'papyruspp.tsv.xz').write_bytes(b'x')
        # structures2d.sd.xz intentionally not created -> downloaded=False

        with mock.patch.object(IO, 'get_papyrus_links', return_value=fake_links):
            df = IO.get_downloaded_papyrus_files(root_folder=self._tmpdir.name)

        self.assertEqual(set(df['short_name']), {'papyrus++', '2D_structures'})
        got = df.set_index('short_name')['downloaded'].to_dict()
        self.assertTrue(got['papyrus++'])
        self.assertFalse(got['2D_structures'])


class TestConvertXzToGz(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_roundtrips_content(self):
        src = Path(self._tmpdir.name) / 'in.tsv.xz'
        with lzma.open(src, 'wb') as fh:
            fh.write(b'a\tb\n1\t2\n')
        dst = Path(self._tmpdir.name) / 'out.tsv.gz'
        IO.convert_xz_to_gz(src, dst)
        with gzip.open(dst, 'rb') as fh:
            self.assertEqual(fh.read(), b'a\tb\n1\t2\n')

    def test_progress_bar_does_not_affect_output(self):
        src = Path(self._tmpdir.name) / 'in2.tsv.xz'
        with lzma.open(src, 'wb') as fh:
            fh.write(b'x' * (11 * 1_048_576))  # exceed one 10 MB chunk
        dst = Path(self._tmpdir.name) / 'out2.tsv.gz'
        IO.convert_xz_to_gz(src, dst, progress=True)
        with gzip.open(dst, 'rb') as fh:
            self.assertEqual(len(fh.read()), 11 * 1_048_576)

    def test_none_compression_level_defaults_to_9(self):
        src = Path(self._tmpdir.name) / 'in3.tsv.xz'
        with lzma.open(src, 'wb') as fh:
            fh.write(b'hello')
        dst = Path(self._tmpdir.name) / 'out3.tsv.gz'
        IO.convert_xz_to_gz(src, dst, compression_level=None)
        with gzip.open(dst, 'rb') as fh:
            self.assertEqual(fh.read(), b'hello')

    def test_interruption_leaves_no_file_at_destination(self):
        src = Path(self._tmpdir.name) / 'in4.tsv.xz'
        with lzma.open(src, 'wb') as fh:
            fh.write(b'hello')
        dst = Path(self._tmpdir.name) / 'out4.tsv.gz'
        with mock.patch.object(IO.gzip, 'open', side_effect=OSError('boom')):
            with self.assertRaises(OSError):
                IO.convert_xz_to_gz(src, dst)
        self.assertFalse(dst.exists())
        self.assertEqual(list(Path(self._tmpdir.name).glob('*.converting')), [])


class TestConvertGzToXz(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_roundtrips_content(self):
        src = Path(self._tmpdir.name) / 'in.tsv.gz'
        with gzip.open(src, 'wb') as fh:
            fh.write(b'a\tb\n1\t2\n')
        dst = Path(self._tmpdir.name) / 'out.tsv.xz'
        IO.convert_gz_to_xz(src, dst)
        with lzma.open(dst, 'rb') as fh:
            self.assertEqual(fh.read(), b'a\tb\n1\t2\n')

    def test_progress_and_extreme_flag_do_not_affect_output(self):
        src = Path(self._tmpdir.name) / 'in2.tsv.gz'
        with gzip.open(src, 'wb') as fh:
            fh.write(b'y' * (11 * 1_048_576))
        dst = Path(self._tmpdir.name) / 'out2.tsv.xz'
        IO.convert_gz_to_xz(src, dst, progress=True, extreme=True, compression_level=1)
        with lzma.open(dst, 'rb') as fh:
            self.assertEqual(len(fh.read()), 11 * 1_048_576)

    def test_none_compression_level_defaults_to_preset_default(self):
        src = Path(self._tmpdir.name) / 'in3.tsv.gz'
        with gzip.open(src, 'wb') as fh:
            fh.write(b'hello')
        dst = Path(self._tmpdir.name) / 'out3.tsv.xz'
        IO.convert_gz_to_xz(src, dst, compression_level=None)
        with lzma.open(dst, 'rb') as fh:
            self.assertEqual(fh.read(), b'hello')

    def test_interruption_leaves_no_file_at_destination(self):
        src = Path(self._tmpdir.name) / 'in4.tsv.gz'
        with gzip.open(src, 'wb') as fh:
            fh.write(b'hello')
        dst = Path(self._tmpdir.name) / 'out4.tsv.xz'
        with mock.patch.object(IO.lzma, 'open', side_effect=OSError('boom')):
            with self.assertRaises(OSError):
                IO.convert_gz_to_xz(src, dst)
        self.assertFalse(dst.exists())
        self.assertEqual(list(Path(self._tmpdir.name).glob('*.converting')), [])


class TestEveryLongConversionStopsCleanlyOnCtrlC(unittest.TestCase):

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.tmpdir = Path(self._tmpdir.name)

    def _leftovers(self):
        return sorted(p.name for p in self.tmpdir.iterdir()
                      if p.name.endswith(('.converting', '.decompressing', '.downloading')))

    def _xz(self, name: str, payload: bytes) -> Path:
        path = self.tmpdir / name
        with lzma.open(path, 'wb') as fh:
            fh.write(payload)
        return path

    def test_convert_xz_to_parquet_leaves_nothing_behind(self):
        src = self._xz('in.tsv.xz', b'a\tb\n1\t2\n3\t4\n')
        out = self.tmpdir / 'out.parquet'
        with mock.patch.object(IO.pq, 'ParquetWriter', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                IO.convert_xz_to_parquet(src, out, progress=False)
        self.assertFalse(out.exists())
        self.assertEqual(self._leftovers(), [])

    def test_convert_sd_to_parquet_leaves_nothing_behind(self):
        mol = Chem.MolFromSmiles('CCO')
        plain = self.tmpdir / 'mols.sd'
        with Chem.SDWriter(str(plain)) as writer:
            writer.write(mol)
        src = self._xz('mols.sd.xz', plain.read_bytes())
        plain.unlink()
        out = self.tmpdir / 'mols.sd.parquet'
        with mock.patch.object(IO.pq, 'ParquetWriter', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                IO.convert_sd_to_parquet(src, out, progress=False)
        self.assertFalse(out.exists())
        self.assertEqual(self._leftovers(), [])

    def test_convert_gz_to_xz_leaves_nothing_behind(self):
        src = self.tmpdir / 'in.tsv.gz'
        with gzip.open(src, 'wb') as fh:
            fh.write(b'hello')
        out = self.tmpdir / 'out.tsv.xz'
        with mock.patch.object(IO.lzma, 'open', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                IO.convert_gz_to_xz(src, out)
        self.assertFalse(out.exists())
        self.assertEqual(self._leftovers(), [])

    def test_convert_xz_to_gz_leaves_nothing_behind(self):
        src = self._xz('in2.tsv.xz', b'hello')
        out = self.tmpdir / 'out2.tsv.gz'
        with mock.patch.object(IO.gzip, 'open', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                IO.convert_xz_to_gz(src, out)
        self.assertFalse(out.exists())
        self.assertEqual(self._leftovers(), [])


class TestInterruptWatcher(unittest.TestCase):
    """InterruptWatcher turns a recorded Ctrl-C into a KeyboardInterrupt."""

    def test_check_does_nothing_until_a_press_is_recorded(self):
        watcher = IO.InterruptWatcher()
        self.assertFalse(watcher.requested)
        for _ in range(3):
            watcher.check()  # must not raise

    def test_check_raises_after_a_press(self):
        watcher = IO.InterruptWatcher()
        watcher.request()
        self.assertTrue(watcher.requested)
        with self.assertRaises(KeyboardInterrupt):
            watcher.check()

    def test_a_press_is_reported_once(self):
        # A caller that catches it can carry on
        watcher = IO.InterruptWatcher()
        watcher.request()
        with self.assertRaises(KeyboardInterrupt):
            watcher.check()
        self.assertFalse(watcher.requested)
        watcher.check()

    def test_a_press_recorded_from_another_thread_is_seen(self):
        # The console handler runs on a thread Windows creates, not ours.
        watcher = IO.InterruptWatcher()
        thread = threading.Thread(target=watcher.request)
        thread.start()
        thread.join()
        with self.assertRaises(KeyboardInterrupt):
            watcher.check()


class TestRearmPythonInterrupt(unittest.TestCase):
    """rearm_python_interrupt puts Python's Ctrl-C handler back in place."""

    def test_reinstalls_the_handler_python_believes_is_set(self):
        installed = []
        handler = signal.getsignal(signal.SIGINT)
        with mock.patch.object(IO.signal, 'signal',
                               side_effect=lambda num, h: installed.append((num, h))):
            IO.rearm_python_interrupt()
        self.assertEqual(installed, [(signal.SIGINT, handler)])

    def test_leaves_a_non_python_handler_alone(self):
        # SIG_DFL/SIG_IGN are not Python handlers
        with mock.patch.object(IO.signal, 'getsignal', return_value=signal.SIG_DFL):
            with mock.patch.object(IO.signal, 'signal') as mock_signal:
                IO.rearm_python_interrupt()
        mock_signal.assert_not_called()

    def test_off_the_main_thread_it_is_a_no_op(self):
        # signal.signal() raises ValueError off the main thread.
        failures = []

        def run():
            try:
                IO.rearm_python_interrupt()
            except BaseException as exc:  # noqa: BLE001 - the point of the test
                failures.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        self.assertEqual(failures, [])

    def test_survives_a_platform_without_signal_support(self):
        with mock.patch.object(IO.signal, 'getsignal', side_effect=OSError('no signals')):
            IO.rearm_python_interrupt()  # must not raise


class TestWatchForInterrupt(unittest.TestCase):
    """watch_for_interrupt listens for Ctrl-C below the signal RDKit takes."""

    def test_yields_a_watcher_that_starts_quiet(self):
        with IO.watch_for_interrupt() as interrupted:
            self.assertIsInstance(interrupted, IO.InterruptWatcher)
            interrupted.check()  # must not raise

    def test_rearms_pythons_handler_on_the_way_out(self):
        with mock.patch.object(IO, 'rearm_python_interrupt') as mock_rearm:
            with IO.watch_for_interrupt():
                mock_rearm.assert_not_called()
        mock_rearm.assert_called_once_with()

    def test_rearms_pythons_handler_even_when_the_body_raises(self):
        with mock.patch.object(IO, 'rearm_python_interrupt') as mock_rearm:
            with self.assertRaises(KeyboardInterrupt):
                with IO.watch_for_interrupt() as interrupted:
                    interrupted.request()
                    interrupted.check()
        mock_rearm.assert_called_once_with()

    @unittest.skipUnless(sys.platform == 'win32', 'console handlers are Windows-only')
    def test_the_console_handler_is_removed_afterwards(self):
        registered = []
        real_windll = ctypes.WinDLL

        class FakeKernel32:
            SetConsoleCtrlHandler = None

        def fake_windll(name, **kwargs):
            if name != 'kernel32':
                return real_windll(name, **kwargs)
            fake = FakeKernel32()

            def set_handler(callback, add):
                registered.append(bool(add))
                return 1

            fake.SetConsoleCtrlHandler = mock.MagicMock(side_effect=set_handler)
            return fake

        with mock.patch.object(IO.ctypes, 'WinDLL', side_effect=fake_windll):
            with IO.watch_for_interrupt():
                self.assertEqual(registered, [True])
        self.assertEqual(registered, [True, False])

    @unittest.skipUnless(sys.platform == 'win32', 'console handlers are Windows-only')
    def test_a_process_without_a_console_still_gets_a_watcher(self):
        # SetConsoleCtrlHandler fails in a GUI process or a service.
        class FakeKernel32:
            SetConsoleCtrlHandler = None

        real_windll = ctypes.WinDLL

        def fake_windll(name, **kwargs):
            if name != 'kernel32':
                return real_windll(name, **kwargs)
            fake = FakeKernel32()
            fake.SetConsoleCtrlHandler = mock.MagicMock(return_value=0)
            return fake

        with mock.patch.object(IO.ctypes, 'WinDLL', side_effect=fake_windll):
            with IO.watch_for_interrupt() as interrupted:
                interrupted.check()  # must not raise
                self.assertIsInstance(interrupted, IO.InterruptWatcher)

    @unittest.skipUnless(sys.platform == 'win32', 'the hijack this works around is Windows-only')
    def test_a_real_ctrl_c_is_caught_while_rdkit_holds_the_signal(self):
        # RDKit's pattern fingerprinting swallows SIGINT; run in a child process.
        result = _run_ctrl_c_child(_CTRL_C_RDKIT_CHILD)
        self.assertIn('WATCHER FIRED', result, result)
        self.assertNotIn('NEVER ARRIVED', result, result)

    @unittest.skipUnless(sys.platform == 'win32', 'the hijack this works around is Windows-only')
    def test_rdkit_before_2026_09_leaves_the_session_deaf_without_the_guard(self):
        # The guard can go once RDKit older than 2026.09 is no longer supported
        result = _run_ctrl_c_child(_CTRL_C_RDKIT_CHILD, guarded=False)
        if RDKIT_TAKES_CTRL_C:
            self.assertIn('NEVER ARRIVED', result, result)
        else:
            self.assertIn('WATCHER FIRED', result, result)


#: RDKit swallows Ctrl-C before 2026.09
RDKIT_TAKES_CTRL_C = tuple(int(part) for part in rdkit.__version__.split('.')[:2]) < (2026, 9)


#: Fingerprints in a loop and reports whether Ctrl-C reached it
_CTRL_C_RDKIT_CHILD = '''
import ctypes, os, sys, time
sys.path.insert(0, {repo!r})
# The parent starts us in a new process group, where Ctrl-C is off by
# default; re-enable it so the event behaves like one typed at a console.
ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)

from rdkit import Chem
from rdkit.Chem.rdSubstructLibrary import (
    CachedSmilesMolHolder, PatternHolder, SubstructLibrary)
from src.papyrus_scripts.utils.IO import watch_for_interrupt

GUARDED = {guarded!r}
lib = SubstructLibrary(CachedSmilesMolHolder(), PatternHolder(2048))
mol = Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')
lib.AddMol(mol)          # hand RDKit the signal before the parent presses
print('READY', flush=True)

deadline = time.monotonic() + 8
try:
    with watch_for_interrupt() as interrupted:
        while time.monotonic() < deadline:
            if GUARDED:
                interrupted.check()
            lib.AddMol(mol)
    print('NEVER ARRIVED', flush=True)
except KeyboardInterrupt:
    print('WATCHER FIRED', flush=True)
'''


def _run_ctrl_c_child(source: str, guarded: bool = True, timeout: float = 60.0) -> str:
    """Run *source* in a child process, send it a real Ctrl-C, return its output."""
    repo = str(Path(__file__).resolve().parents[1])
    with tempfile.TemporaryDirectory() as tmpdir:
        script = Path(tmpdir) / 'ctrl_c_child.py'
        script.write_text(source.format(repo=repo, guarded=guarded), encoding='utf-8')
        out_path = Path(tmpdir) / 'out.txt'
        with open(out_path, 'w', encoding='utf-8') as out:
            proc = subprocess.Popen(  # noqa: S603 - runs our own script
                [sys.executable, str(script)], cwd=repo, stdout=out,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            # Wait for the child's loop
            started = time.monotonic()
            while time.monotonic() - started < 30:
                if 'READY' in out_path.read_text(encoding='utf-8', errors='replace'):
                    break
                time.sleep(0.1)
            time.sleep(0.5)
            sent = ctypes.windll.kernel32.GenerateConsoleCtrlEvent(
                signal.CTRL_C_EVENT, proc.pid,
            )
            if not sent:
                # No console, e.g. on some CI hosts
                proc.kill()
                proc.wait()
                raise unittest.SkipTest('this process has no console to send Ctrl-C from')
            try:
                proc.wait(timeout=timeout)
                note = ''
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                note = '\n[child had to be killed]'
        return out_path.read_text(encoding='utf-8', errors='replace') + note


if __name__ == '__main__':
    unittest.main()
