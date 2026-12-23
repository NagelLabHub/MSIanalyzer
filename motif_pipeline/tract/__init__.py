"""Engine v2: repeat length of user-defined markers, measured between the reference bases on each side of the repeat.

Engine v2 has only been tested on synthetic reads. Engine v1 is the original MSIanalyzer engine and is unchanged.
"""
from .measure import REASONS, ReadResult, measure_read
from .reference import DesignError, LocusDesign, design_locus
from .simulate import simulate_reads, write_fastq
from .units import consensus_structure, describe_tract, unit_label

__all__ = [
    "DesignError", "LocusDesign", "design_locus",
    "REASONS", "ReadResult", "measure_read",
    "unit_label", "describe_tract", "consensus_structure",
    "simulate_reads", "write_fastq",
]


def __getattr__(name):
    # run_v2_marker and check_v2_marker are loaded on first use, so that measuring reads does not need the table and plot
    # code.
    if name in ("run_v2_marker", "check_v2_marker"):
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
