# -*- coding: utf-8 -*-

"""Filter chains of test_oop.py and the rows each must yield."""

from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from src.papyrus_scripts import preprocess

#: Rows every scenario must yield, unless it names a lower floor.
MIN_ROWS = 100


@dataclass(frozen=True)
class Scenario:
    """One filter chain of test_oop.py and the rows it must yield."""

    name: str
    #: (bioactivities, protein targets) -> filtered bioactivities
    chain: Callable[[pl.DataFrame | pl.LazyFrame, pl.DataFrame], pl.DataFrame | pl.LazyFrame]
    #: (stereo, plusplus) -> rows required
    min_rows: Callable[[bool, bool], int] = lambda stereo, plusplus: MIN_ROWS
    #: Each must match at least one row
    must_include: tuple[pl.Expr, ...] = ()


def medium_quality_kinase(data, proteins):
    data = preprocess.keep_quality(data, 'medium')
    return preprocess.keep_protein_class(data, proteins, classes={'l2': 'Kinase'})


def all_quality_human_adenosine_receptors_ic50(data, proteins):
    data = preprocess.keep_organism(data, proteins, organism='Homo sapiens (Human)')
    data = preprocess.keep_protein_class(data, proteins, classes={'l5': 'Adenosine receptor'})
    return preprocess.keep_type(data, activity_types='ic50')


def chembl_mouse_cc_chemokine_receptors_ki_and_kd(data, proteins):
    data = preprocess.keep_source(data, 'chembl')
    data = preprocess.keep_organism(data, proteins, organism='Mus musculus (Mouse)')
    data = preprocess.keep_protein_class(data, proteins, classes={'l5': 'CC chemokine receptor'})
    # Drop CCL2 and CCL5
    data = preprocess.keep_not_match(data, 'accession', ['P13500', 'P13501'])
    return preprocess.keep_type(data, activity_types=['ki', 'kd'])


def sharma_klaeger_christmann_egfr_specific_mutants_no_chirality(data, proteins):
    # Human EGFR, from its accession
    data = preprocess.keep_accession(data, 'P00533')
    data = preprocess.keep_match(data, 'target_id', ['P00533_L858R', 'P00533_L861Q'])
    # Molecules without chiral centers only
    data = preprocess.keep_contains(data, 'InChIKey', 'UHFFFAOYSA')
    data = preprocess.keep_source(data, ['sharma', 'klaeger', 'christmann'])
    return preprocess.keep_not_contains(data, 'InChIKey', '-O$', regex=True)


SCENARIOS = {
    scenario.name: scenario for scenario in (
        Scenario('medium_quality_kinase', medium_quality_kinase),
        Scenario(
            'all_quality_human_adenosine_receptors_ic50',
            all_quality_human_adenosine_receptors_ic50,
            # Papyrus++ holds few of them
            min_rows=lambda stereo, plusplus: 10 if plusplus else MIN_ROWS,
        ),
        Scenario(
            'chembl_mouse_cc_chemokine_receptors_ki_and_kd',
            chembl_mouse_cc_chemokine_receptors_ki_and_kd,
            min_rows=lambda stereo, plusplus: 10,
            # The test expects both
            must_include=(
                (pl.col('type_Ki').cast(pl.Utf8) == '1') & (pl.col('type_KD').cast(pl.Utf8) == '0'),
                (pl.col('type_KD').cast(pl.Utf8) == '1') & (pl.col('type_Ki').cast(pl.Utf8) == '0'),
            ),
        ),
        Scenario(
            'sharma_klaeger_christmann_egfr_specific_mutants_no_chirality',
            sharma_klaeger_christmann_egfr_specific_mutants_no_chirality,
            min_rows=lambda stereo, plusplus: 10,
            # The test expects both
            must_include=(pl.col('target_id') == 'P00533_L858R', pl.col('target_id') == 'P00533_L861Q'),
        ),
    )
}
