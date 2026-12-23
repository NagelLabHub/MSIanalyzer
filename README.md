# MSIanalyzer  

**MSIanalyzer** is a flexible pipeline for high-resolution analysis and visualization of Microsatellite Instability (MSI) and tandem repeat regions from sequencing reads.



## Key Features

- **Universal Repeat Region Analysis** – Supports user-defined primers targeting **any repetitive motif region**.
- **Per-Read Repeat Count Quantification** – High-resolution repeat unit counting for accurate MSI profiling.
- **Detailed Indel Characterization** – Precise detection and annotation of interruptions in repeat sequences.
- **Customized Pileup Visualizations** – Clear visual summaries of coverage, repeats, indels, and genomic context.
- **Optimized for Nanopore Data** – Designed to tolerate higher error rates and fully leverage ONT long-read sequencing.
- **Cluster-Aware Statistical Analysis** – Incorporates read clustering to enhance detection of sample-level differences.
- **EMAST and Other User-Defined Repeats (new in 2.0.0)** – Measures repeats with units of 2 to 6 bases. See [EMAST](#emast).



## Installation

```bash
pip install git+https://github.com/NagelLabHub/MSIanalyzer.git
```

## Quick Usage Example
A ready-to-run Google Colab notebook is available [here](https://colab.research.google.com/drive/13PjP7rVajoGOFAizytyXdfj6Souv2cts?usp=sharing) to demonstrate an example run of `MSIanalyzer` using the built-in example data.

To run `MSIanalyzer` via the command line, download this repository and use the following examples from the repository folder:

```bash
# Run analysis on a single marker (without or with sample comparison)
msianalyzer run-marker BAT25 examples/example_marker.json
msianalyzer run-marker BAT25 examples/example_marker.json --run-tests

# Run batch analysis on all markers in the JSON (can use '--threads' for parrallel processing)
# '--skip-variant-summary' leaves out the interruption tables and plots. The BAT26 example has no interruptions to draw
msianalyzer run-batch examples/example_marker.json --skip-variant-summary

# Generate pileup visualization for FASTQ file(s). This also needs the programs minimap2 and samtools,
# for example from: conda install -c conda-forge -c bioconda minimap2 samtools
msianalyzer pileup examples/fastq_example/BVSBWG_3_500x.fastq examples/hg38/chr4_BAT25.fa
```

## EMAST

**Without coding:** open the notebook [EMAST_quickstart.ipynb](notebooks/EMAST_quickstart.ipynb) in Google Colab, or use [this link](https://colab.research.google.com/github/NagelLabHub/MSIanalyzer/blob/v2.0.0/notebooks/EMAST_quickstart.ipynb).

**With the command line,** from the repository folder:

```bash
# Run the synthetic example
msianalyzer run-batch examples/emast/synthetic_example.json

# Use your own reads: copy examples/emast_marker.json to examples/my_markers.json,
# add your FASTQ files there and change "enabled" to true for the markers you use
msianalyzer check examples/my_markers.json
msianalyzer run-batch examples/my_markers.json
```

The [EMAST guide](docs/EMAST_GUIDE.md) explains the markers, settings and output files.

## Citation

If you use this software, please cite: 

Zhai T, Cheong A, Laverty DJ, Nagel ZD. MSIanalyzer: Targeted Nanopore Sequencing Enables Single Nucleotide Resolution Analysis of Microsatellite Instability Diversity. *J Mol Biol* 2026;438(15):169812. https://doi.org/10.1016/j.jmb.2026.169812
