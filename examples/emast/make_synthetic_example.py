"""Make the synthetic EMAST example: reads of the marker D20S82 for one "Normal" and one "Tumor" sample.

These reads are made by a computer. They are not patient data and not sequencing data. The repeat lengths are chosen
freely to show how the output looks; they say nothing about real tumors.

    python examples/emast/make_synthetic_example.py            writes the FASTQ files into the folder "synthetic"
    python examples/emast/make_synthetic_example.py FOLDER     writes them into FOLDER

The same script always gives the same reads.
"""
import json
import sys
from pathlib import Path

from motif_pipeline.tract import design_locus, simulate_reads, write_fastq

HERE = Path(__file__).resolve().parent
READS = 300                           # per sample
QUALITY = 20                          # about 1 error in 100 bases


def repeat(units):
    """The D20S82 repeat with this number of units in its longest run. The reference (hg38) has 18."""
    return "AAAG" * 3 + "AA" + "AAAG" * units + "GG" + "AAAG" * 2


SAMPLES = {
    "normal": [(repeat(18), 1.0)],                                          # 96 bp
    "tumor": [(repeat(18), 0.5), (repeat(17), 0.3), (repeat(20), 0.2)],     # 96 bp, 92 bp (-4) and 104 bp (+8)
}


def main(folder=HERE / "synthetic"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    marker = json.loads((HERE / "synthetic_example.json").read_text(encoding="utf-8"))["markers"]["D20S82_synthetic"]
    reference = "".join((HERE / marker["reference"]).read_text(encoding="utf-8").splitlines()[1:])
    design = design_locus("D20S82", marker["motif"], marker["seq1"], marker["seq2"], reference, marker["repeat_region"])
    assert design.ref_tract == repeat(18)
    left, right = design.amplicon[:design.tract_start], design.amplicon[design.tract_end:]
    for seed, (sample, alleles) in enumerate(SAMPLES.items(), 1):
        reads = simulate_reads(left, alleles, right, READS, quality=QUALITY, seed=seed, name_prefix=f"synthetic_{sample}_")
        path = folder / f"synthetic_{sample}_D20S82.fastq"
        write_fastq(reads, path)
        print(f"{path}: {len(reads)} synthetic reads")


if __name__ == "__main__":
    main(*sys.argv[1:2])
