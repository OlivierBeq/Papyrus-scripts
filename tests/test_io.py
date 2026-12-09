# -*- coding: utf-8 -*-

"""Unit tests for papyrus_scripts.utils.IO.

These tests avoid network access and real Papyrus downloads: pystow's home
directory is redirected to a temporary folder, and offline fixture files
(the ones shipped with the package) are used for version/alias resolution.
"""

import gzip
import json
import lzma
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import pandas as pd
import polars as pl
import pyarrow.parquet as pq
from rdkit import Chem

from src.papyrus_scripts.utils import IO


class TestConvertXzToParquet(unittest.TestCase):
    """convert_xz_to_parquet reads with pandas.read_csv(chunksize=...,
    compression='xz') and writes each chunk via a streaming
    pyarrow.parquet.ParquetWriter - no intermediate decompressed file ever
    touches disk. Replaced an earlier implementation that decompressed to a
    temp file first and used Polars' scan_csv(...).sink_parquet(...)
    (falling back to splitting into row-bounded pieces above 2 GiB when
    even that wasn't enough): benchmarked on an 8M-row/3.3 GB-decompressed
    synthetic file, the old approach peaked at 3.2 GB RSS / 6.7 GB extra
    disk vs. 379 MB RSS / 50 MB extra disk here, and separately OOM-killed
    a real 39-47 GB Papyrus 3D bioactivity file (version 2024.09.1)
    outright on a 31 GB-RAM machine - this implementation has no such
    failure mode since it never materialises more than `chunksize` rows.
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_unschema_dcolumn_with_late_na_does_not_crash(self):
        # Regression test: real Papyrus releases have shipped columns
        # absent from data_types.json (e.g. a "Year" column on the 3D
        # bioactivity file of version 2024.09.1, holding literal "NA" for
        # some rows). Unlike Polars, pandas has no nullable-by-default
        # integer type - a numeric column containing NA/NaN upcasts to
        # float64 rather than crashing, which is the expected, documented
        # behavior here (not a bug): pass an explicit schema_overrides
        # entry (e.g. pl.Int64, mapped to pandas' nullable "Int64") for any
        # column that must stay integer-typed despite missing values.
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
        # A column not covered by schema_overrides can be inferred with a
        # different uniform dtype in different chunks - here, with
        # null_values=[] (so "NA" stays a literal string) and a tiny
        # chunksize, one chunk's Year column is all-numeric (infers int64)
        # while another holds the "NA" string (infers object/string).
        # ParquetWriter would reject writing the second chunk against the
        # first chunk's schema; convert_xz_to_parquet detects this before
        # that happens and restarts the whole conversion with Year forced
        # to 'string' from the first row, so it succeeds instead of raising.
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
        # Regression test: a conversion that OOM-killed partway through
        # (real incident on the 3D bioactivity file of 2024.09.1) left a
        # truncated, invalid file sitting at output_file - a hard kill
        # skips all Python try/finally cleanup, so writing must happen
        # under a different name, only renamed into place on success.
        # A hard kill can't be simulated directly, so a write failure is
        # forced deterministically instead, on the second chunk written.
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

        with (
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

    def test_legitimately_quoted_multiline_field_is_reconstructed_not_split(self):
        # Regression test for a bad "fix" that shipped and was reverted:
        # some Papyrus columns (InChI_AuxInfo, doc_id/citation fields)
        # legitimately hold values with an embedded literal '"' and even a
        # literal newline, properly RFC4180-quoted (doubled "" for a literal
        # quote, wrapped in "..." to allow embedded newlines) by the
        # exporter. A prior change disabled quote handling entirely,
        # believing stray quotes were corrupting row counts - confirmed on
        # the real Papyrus++ file of 2022.08.1 that this was backwards:
        # disabling quoting corrupted a genuine multi-line record
        # (BXNJHAXVSOCGBA_on_P68400_WT) into 3 garbage fragment rows
        # instead of the correct single reconstructed row. Default quoting
        # must stay enabled and must correctly reconstruct this pattern.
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
        # Every row is read and written chunk-by-chunk regardless of
        # chunksize - a small chunksize (forcing many chunks for this
        # ~500-row file) must produce output identical to a large one
        # (a single chunk). schema_overrides pins 'Year' to a nullable
        # dtype so per-chunk inference can't disagree between chunks.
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
        # Regression test: a real Papyrus release has shipped a column
        # documented as integer in data_types.json that actually holds
        # fraction-valued data for that release. Handing pandas the strict
        # nullable integer dtype directly for such a column crashes its C
        # parser outright ("TypeError: cannot safely cast non-equivalent
        # float64 to int64") the instant it reaches such a value - the
        # column must instead come out as Float64, losslessly.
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
        # Same as above, but the fraction only appears well past the first
        # chunk - by the time it's discovered, earlier chunks have already
        # been written to the ParquetWriter with 'score' as Int64, so the
        # whole conversion must restart with it forced to Float64 from the
        # first row, exactly like the existing inferred-dtype drift healing.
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

    def __init__(self, row_totals=(), raise_schema_error=False):
        self.calls = []
        self._row_totals = row_totals
        self._raise_schema_error = raise_schema_error

    def convert(self, input_path, output_path, **kwargs):
        self.calls.append(kwargs)
        if self._raise_schema_error:
            raise self.SchemaError('file holds a column the schema does not name')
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
    """The schemas come from this project's own data_types.json."""

    def test_reads_without_any_downloaded_file(self):
        # The release's own data_types.json is not needed
        with tempfile.TemporaryDirectory() as d:
            pv = IO.PapyrusVersion(version='2022.04.2')
            module = IO.papyrus_version_module(pv, root_folder=d)
            schemas = IO.load_data_type_schemas(module)
        self.assertEqual(schemas['papyrus']['pchembl_value_Mean'], pl.Float64)
        self.assertEqual(schemas['papyrus']['Activity_ID'], pl.Utf8)

    def test_version_argument_takes_precedence_over_module(self):
        schemas = IO.load_data_type_schemas(version='2024.09.2')
        self.assertEqual(schemas['papyrus']['Activity_ID'], pl.Utf8)

    def test_accepts_a_papyrusversion_object(self):
        # As passed by download_papyrus
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)  # no "unknown release"
            schemas = IO.load_data_type_schemas(version=IO.PapyrusVersion(version='2022.11.4'))
        self.assertEqual(schemas['mordred_2D']['ATS0Z'], pl.Float64)

    def test_old_format_version_key_resolves_too(self):
        # '05.6' is the old name of 2022.11.4
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            schemas = IO.load_data_type_schemas(version='05.6')
        self.assertEqual(schemas['mordred_2D']['ATS0Z'], pl.Float64)

    def test_resolves_dtypes_that_differ_between_releases(self):
        # Many mordred and mold2 columns change dtype between releases.
        self.assertEqual(IO.load_data_type_schemas(version='2022.11.3')['mordred_2D']['ATS0Z'], pl.Int64)
        self.assertEqual(IO.load_data_type_schemas(version='2022.11.4')['mordred_2D']['ATS0Z'], pl.Float64)
        self.assertEqual(IO.load_data_type_schemas(version='2022.08.3')['mold2']['D159'], pl.Float64)
        self.assertEqual(IO.load_data_type_schemas(version='2024.09.2')['mold2']['D159'], pl.Int64)

    def test_fills_gaps_the_released_schemas_leave(self):
        # Columns no release types
        s = IO.load_data_type_schemas(version='2022.08.3')
        self.assertEqual(s['CDDD']['connectivity'], pl.Utf8)      # absent from the shipped CDDD section
        self.assertEqual(s['E3FP']['InChIKey'], pl.Utf8)
        self.assertEqual(s['unirep']['target_id'], pl.Utf8)       # shipped section keys it TARGET_NAME
        # 'TopoPSA(NO)' is shipped truncated as 'TopoPSA(NO'
        self.assertNotIn('TopoPSA(NO', s['mordred_2D'])
        self.assertEqual(IO.data_type_section_default('mordred_2D'), pl.Float64)

    def test_proteins_section_is_complete_though_never_shipped(self):
        s = IO.load_data_type_schemas(version='2024.09.2')['proteins']
        self.assertEqual(s['target_id'], pl.Utf8)
        self.assertEqual(s['Length'], pl.Int32)
        self.assertEqual(s['Sequence'], pl.Utf8)

    def test_narrow_sections_are_enumerated_in_full(self):
        # reader.py passes 'papyrus' to the Polars scan, so it must be complete
        s = IO.load_data_type_schemas(version='2024.09.2')
        self.assertEqual(len(s['papyrus']), 32)
        for col in ('TID', 'doc_id', 'Year', 'all_doc_ids', 'all_years'):
            self.assertIn(col, s['papyrus'])
        self.assertEqual(s['papyrus']['Year'], pl.Int32)

    def test_wide_sections_collapse_to_a_section_default(self):
        # A section whose columns share one dtype lists only its exceptions.
        s = IO.load_data_type_schemas(version='2024.09.2')
        self.assertEqual(list(s['ECFP6']), ['connectivity'])
        self.assertEqual(list(s['prodec']), ['target_id'])
        self.assertEqual(IO.data_type_section_default('ECFP6'), pl.UInt8)
        self.assertEqual(IO.data_type_section_default('prodec'), pl.Float64)

    def test_fingerprint_bits_are_narrowed_to_uint8(self):
        # Papyrus declares all 2048 bits as 'int', but they are 0 or 1.
        self.assertEqual(IO.data_type_section_default('E3FP'), pl.UInt8)

    def test_unknown_release_warns_and_falls_back_to_defaults(self):
        with self.assertWarns(RuntimeWarning):
            schemas = IO.load_data_type_schemas(version='2099.01.1')
        self.assertEqual(schemas['papyrus']['Activity_ID'], pl.Utf8)

    def test_section_default_is_none_for_unknown_section(self):
        self.assertIsNone(IO.data_type_section_default('not_a_section'))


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
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(IO.enough_disk_space(d, required=1))

    def test_enough_disk_space_false_for_huge_requirement(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(IO.enough_disk_space(d, required=10 ** 18))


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
        # Regression test: every old-format string maps to exactly one
        # revision, so selecting it isn't resolving any real ambiguity -
        # it used to warn "revision not provided" regardless, which fired
        # on every call that resolves an already-downloaded old-format
        # version (e.g. via get_downloaded_versions), not just on genuinely
        # underspecified input.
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
        # Regression test: revision.max() on the string 'revision' column
        # used to pick the lexicographically greatest string ('9' > '10'),
        # not the numerically greatest one. Simulate an alias that has
        # reached a double-digit revision and check every code path that
        # calls max()/comparisons on 'revision' resolves to '10', not '9'.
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
        # Regression test: process_data_version('latest') used to construct
        # PapyrusVersion(version='latest'), which resolves against the
        # *globally* known aliases table regardless of what's downloaded -
        # contradicting its own docstring's claim that 'latest' "resolves to
        # the newest downloaded version." Requesting 'latest' used to raise
        # ValueError whenever the globally newest release (05.7/2024.09.2)
        # hadn't been downloaded yet, even though older versions were present.
        self._write_downloaded_versions(['05.4', '05.5'])  # 05.7 is the true latest release
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            v = IO.process_data_version('latest', root_folder=self._tmpdir.name)
        self.assertEqual(v.version_old_fmt, '05.5')

    def test_is_local_version_available_false_on_invalid_version(self):
        # Regression-shaped test: an unresolvable version string must be
        # reported as "not available" (False), not propagate the ValueError
        # PapyrusVersion(...) raises while constructing it.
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
        # Regression test: get_num_rows_in_file called
        # papyrus_version_module(pv) without forwarding root_folder, whose
        # own default (root_folder=None) triggers _set_root_folder(None),
        # which *deletes* the PYSTOW_HOME env var this function had just set
        # two lines earlier - so data_size.json was always read from the
        # default pystow home, silently ignoring the caller's root_folder.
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


if __name__ == '__main__':
    unittest.main()
