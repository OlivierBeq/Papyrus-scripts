# -*- coding: utf-8 -*-

"""Unit tests for papyrus_scripts.fingerprint.

Missing optional dependencies are simulated by patching HAS_PYBEL/HAS_FPSIM2.
"""

import contextlib
import itertools
import unittest
from unittest.mock import patch

from rdkit import Chem

from src.papyrus_scripts import fingerprint as fp

FPSIM2_AVAILABLE = fp.HAS_FPSIM2
PYBEL_AVAILABLE = fp.HAS_PYBEL


@contextlib.contextmanager
def without_optional_dependencies(openbabel: bool = False, fpsim2: bool = False):
    """Pretend openbabel and/or FPSim2 are not installed."""
    with patch.object(fp, 'HAS_PYBEL', fp.HAS_PYBEL and not openbabel), \
            patch.object(fp, 'HAS_FPSIM2', fp.HAS_FPSIM2 and not fpsim2):
        yield


#: each way the optional dependencies can be missing, named for subTest
MISSING_DEPENDENCIES = {
    'openbabel': dict(openbabel=True),
    'FPSim2': dict(fpsim2=True),
    'openbabel and FPSim2': dict(openbabel=True, fpsim2=True),
}

# RDKit-based fingerprints (no openbabel).
RDKIT_FP_CLASSES = [
    fp.MACCSKeysFingerprint,
    fp.AvalonFingerprint,
    fp.MorganFingerprint,
    fp.TopologicalTorsionFingerprint,
    fp.AtomPairFingerprint,
    fp.RDKitTopologicalFingerprint,
    fp.RDKPatternFingerprint,
]

# OpenBabel-based fingerprints.
OB_FP_CLASSES = [fp.FP2Fingerprint, fp.FP3Fingerprint, fp.FP4Fingerprint]


class TestFingerprintConstruction(unittest.TestCase):

    def test_length_from_nbits(self):
        f = fp.MorganFingerprint(nBits=512)
        self.assertEqual(f.length, 512)

    def test_length_from_fpsize(self):
        f = fp.RDKitTopologicalFingerprint(fpSize=1024)
        self.assertEqual(f.length, 1024)

    def test_length_hardcoded_for_maccs(self):
        f = fp.MACCSKeysFingerprint()
        self.assertEqual(f.length, 166)

    def test_repr_contains_name_and_length_and_hash(self):
        f = fp.MorganFingerprint(nBits=256)
        r = repr(f)
        self.assertIn('Morgan', r)
        self.assertIn('256bits', r)
        self.assertIn(f._hash, r)

    def test_hash_is_deterministic_for_same_params(self):
        f1 = fp.MorganFingerprint(radius=2, nBits=2048)
        f2 = fp.MorganFingerprint(radius=2, nBits=2048)
        self.assertEqual(f1._hash, f2._hash)
        self.assertEqual(repr(f1), repr(f2))

    def test_hash_differs_for_different_params(self):
        f1 = fp.MorganFingerprint(radius=2, nBits=2048)
        f2 = fp.MorganFingerprint(radius=3, nBits=2048)
        self.assertNotEqual(f1._hash, f2._hash)

    def test_hash_differs_across_fingerprint_types(self):
        f1 = fp.MorganFingerprint()
        f2 = fp.AvalonFingerprint()
        self.assertNotEqual(f1._hash, f2._hash)


class TestAllFingerprintsConstruct(unittest.TestCase):
    """Every fingerprint constructs with defaults and reprs sanely."""

    def test_construct_and_repr(self):
        for cls in RDKIT_FP_CLASSES:
            with self.subTest(fingerprint=cls.__name__):
                f = cls()
                self.assertGreater(f.length, 0)
                self.assertIn(f.name, repr(f))
                self.assertIn(f._hash, repr(f))

    @unittest.skipUnless(PYBEL_AVAILABLE and FPSIM2_AVAILABLE, 'requires openbabel and FPSim2')
    def test_construct_and_repr_openbabel(self):
        for cls in OB_FP_CLASSES:
            with self.subTest(fingerprint=cls.__name__):
                f = cls()
                self.assertGreater(f.length, 0)
                self.assertIn(f.name, repr(f))
                self.assertIn(f._hash, repr(f))

    def test_openbabel_fingerprints_raise_import_error_when_deps_missing(self):
        for cls, (missing, flags) in itertools.product(OB_FP_CLASSES, MISSING_DEPENDENCIES.items()):
            with self.subTest(fingerprint=cls.__name__, missing=missing), \
                    without_optional_dependencies(**flags), self.assertRaises(ImportError) as caught:
                cls()
            # The message names what is missing, and only that.
            for dependency, installed in (('openbabel', PYBEL_AVAILABLE), ('FPSim2', FPSIM2_AVAILABLE)):
                if dependency in missing or not installed:
                    self.assertIn(dependency, str(caught.exception))
                else:
                    self.assertNotIn(dependency, str(caught.exception))


class TestFingerprintLengthLookupByName(unittest.TestCase):
    """Exercises Fingerprint.__init__'s name-based length lookup directly, by
    calling it with a plain, unrelated object as 'self' - this deliberately
    avoids ever subclassing Fingerprint here, since any such subclass would
    permanently register in Fingerprint.__subclasses__() and pollute
    derived()/get_fp_from_name() for every other test in this file.
    """

    class _Holder:
        """Unrelated to Fingerprint - just something with a writable __dict__."""

    def _init(self, name, params, call_func):
        obj = self._Holder()
        fp.Fingerprint.__init__(obj, name, params, call_func)
        return obj

    def test_fp2_length(self):
        self.assertEqual(self._init('FP2', {}, 'fp2').length, 1024)

    def test_fp3_length(self):
        self.assertEqual(self._init('FP3', {}, 'fp3').length, 55)

    def test_fp4_length(self):
        self.assertEqual(self._init('FP4', {}, 'fp4').length, 307)

    def test_unrecognised_name_without_nbits_or_fpsize_raises(self):
        with self.assertRaises(ValueError):
            self._init('Bogus', {}, 'bogus')


class TestFingerprintDerived(unittest.TestCase):

    def test_derived_lists_all_leaf_subclasses(self):
        names = {cls.__name__ for cls in fp.Fingerprint.derived()}
        expected = {
            'MorganFingerprint', 'AvalonFingerprint', 'MACCSKeysFingerprint',
            'TopologicalTorsionFingerprint', 'AtomPairFingerprint',
            'RDKitTopologicalFingerprint', 'RDKPatternFingerprint',
            'FP2Fingerprint', 'FP3Fingerprint', 'FP4Fingerprint',
        }
        self.assertEqual(names, expected)

    def test_derived_on_leaf_class_returns_itself(self):
        self.assertEqual(fp.MorganFingerprint.derived(), fp.MorganFingerprint)


class TestGetFpFromName(unittest.TestCase):

    def test_get_available_fingerprint_by_name(self):
        f = fp.get_fp_from_name('Morgan')
        self.assertIsInstance(f, fp.MorganFingerprint)

    def test_get_available_fingerprint_forwards_kwargs(self):
        f = fp.get_fp_from_name('Morgan', nBits=128)
        self.assertEqual(f.length, 128)

    def test_synonyms(self):
        for name in ('RDKit', 'RDKitTopological', 'Topological'):
            with self.subTest(name=name):
                self.assertIsInstance(fp.get_fp_from_name(name), fp.RDKitTopologicalFingerprint)
        for name in ('RDKitPattern', 'Pattern'):
            with self.subTest(name=name):
                self.assertIsInstance(fp.get_fp_from_name(name), fp.RDKPatternFingerprint)
        self.assertEqual(fp.Fingerprint.from_name('Topological', fpSize=512).length, 512)

    def test_unknown_name_raises_value_error(self):
        # Regression test: the error message used to be a raw string
        # (r'Fingerprint {fp_name} not available'), so {fp_name} was never
        # interpolated and the message showed the literal placeholder
        # instead of the actual, unrecognised name.
        with self.assertRaises(ValueError) as ctx:
            fp.get_fp_from_name('NotAFingerprint')
        self.assertIn('NotAFingerprint', str(ctx.exception))

    def test_unavailable_fingerprint_raises_value_error_not_import_error(self):
        # Regression test: get_fp_from_name used to instantiate every known
        # Fingerprint subclass to build its name lookup, so requesting *any*
        # fingerprint (even one with no optional dependencies) would crash
        # with an unrelated ImportError if openbabel/FPSim2 were missing.
        for missing, flags in MISSING_DEPENDENCIES.items():
            with self.subTest(missing=missing), without_optional_dependencies(**flags):
                with self.assertRaises(ValueError):
                    fp.get_fp_from_name('FP2')
                # Fingerprints without optional dependencies are still found.
                f = fp.get_fp_from_name('MACCSKeys')
                self.assertIsInstance(f, fp.MACCSKeysFingerprint)

    @unittest.skipUnless(FPSIM2_AVAILABLE and PYBEL_AVAILABLE, 'requires openbabel and FPSim2')
    def test_openbabel_fingerprints_are_found_by_name_when_installed(self):
        self.assertIsInstance(fp.get_fp_from_name('FP2'), fp.FP2Fingerprint)


@unittest.skipUnless(FPSIM2_AVAILABLE, 'requires FPSim2')
class TestFingerprintGetWithFPSim2(unittest.TestCase):

    def test_get_returns_bits_and_popcount(self):
        mol = Chem.MolFromSmiles('CCO')
        f = fp.MorganFingerprint(radius=2, nBits=64)
        result = f.get(mol)
        # bits, word width from FPSim2's own BitStrToIntList, + popcount.
        expected_words = len(fp.BitStrToIntList('0' * f.length))
        self.assertEqual(len(result), expected_words + 1)

    def test_get_returns_bits_and_popcount_for_every_rdkit_fingerprint(self):
        mol = Chem.MolFromSmiles('c1ccccc1O')  # phenol
        for cls in RDKIT_FP_CLASSES:
            with self.subTest(fingerprint=cls.__name__):
                f = cls()
                result = f.get(mol)
                expected_words = len(fp.BitStrToIntList('0' * f.length))
                self.assertEqual(len(result), expected_words + 1)
                popcount = result[-1]
                self.assertGreaterEqual(popcount, 0)
                self.assertLessEqual(popcount, f.length)


@unittest.skipUnless(FPSIM2_AVAILABLE and PYBEL_AVAILABLE, 'requires FPSim2 and openbabel')
class TestFingerprintGetWithOpenBabel(unittest.TestCase):
    """OBFingerprint.get() (FP2/FP3/FP4) - a real computation, not just length/name lookups."""

    EXPECTED_LENGTHS = {
        fp.FP2Fingerprint: 1024,
        fp.FP3Fingerprint: 55,
        fp.FP4Fingerprint: 307,
    }

    def test_get_returns_bits_and_popcount_for_every_openbabel_fingerprint(self):
        mol = Chem.MolFromSmiles('c1ccccc1O')  # phenol
        for cls in OB_FP_CLASSES:
            with self.subTest(fingerprint=cls.__name__):
                f = cls()
                self.assertEqual(f.length, self.EXPECTED_LENGTHS[cls])
                result = f.get(mol)
                expected_words = len(fp.BitStrToIntList('0' * f.length))
                self.assertEqual(len(result), expected_words + 1)
                popcount = result[-1]
                self.assertGreater(popcount, 0)
                self.assertLessEqual(popcount, f.length)


class TestFingerprintGetWithoutFPSim2(unittest.TestCase):

    def test_get_raises_import_error(self):
        mol = Chem.MolFromSmiles('CCO')
        f = fp.MorganFingerprint(nBits=64)
        with without_optional_dependencies(fpsim2=True), self.assertRaises(ImportError) as caught:
            f.get(mol)
        self.assertIn('FPSim2', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
