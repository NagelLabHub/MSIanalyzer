# MSIanalyzer  

**MSIanalyzer** is a flexible pipeline for high-resolution analysis and visualization of Microsatellite Instability (MSI) and tandem repeat regions from sequencing reads.



## Key Features

- **Universal Repeat Region Analysis** – Supports user-defined primers targeting **any repetitive motif region**.
- **Per-Read Repeat Count Quantification** – High-resolution repeat unit counting for accurate MSI profiling.
- **Detailed Indel Characterization** – Precise detection and annotation of interruptions in repeat sequences.
- **Customized Pileup Visualizations** – Clear visual summaries of coverage, repeats, indels, and genomic context.
- **Optimized for Nanopore Data** – Designed to tolerate higher error rates and fully leverage ONT long-read sequencing.
- **Cluster-Aware Statistical Analysis** – Incorporates read clustering to enhance detection of sample-level differences.
- **EMAST and Other User-Defined Repeats (new in 2.0.0)** – A second engine measures repeats with units of 2 to 6 bases. See [Two Engines](#two-engines).



## Two Engines

MSIanalyzer has two engines. Each marker in your config file runs on one of them.

| | Engine v1 | Engine v2 (new in 2.0.0) |
|---|---|---|
| What it is | The original MSIanalyzer engine for MSI. It is unchanged. | A new engine for EMAST (tetranucleotide repeats such as AAAG) and other user-defined repeats with units of 2 to 6 bases |
| When it runs | By default | Only for markers with `"engine": "v2"` |
| Main result | Number of repeat units per read, genotype, optional statistical tests | Repeat length per read in bp and in units. No genotype and no stable/unstable call |
| Tested on | See the article under [Citation](#citation) | **Synthetic reads only. It has not yet been tested on real EMAST samples** |

- Existing config files and commands keep working and give the same results.
- One config file can hold markers for both engines.
- For MSI markers such as BAT25, use engine v1. Engine v2 does not accept repeats of a single base.

Version 2.0.0 was released on December 23, 2026. All changes are listed in the [changelog](CHANGELOG.md).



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

## EMAST Quick Start (Engine v2)

**Without coding:** open the notebook [EMAST_quickstart.ipynb](notebooks/EMAST_quickstart.ipynb) in Google Colab, or use [this link](https://colab.research.google.com/github/NagelLabHub/MSIanalyzer/blob/v2.0.0/notebooks/EMAST_quickstart.ipynb). You choose a marker, upload your FASTQ files and download the results.

**With the command line,** first run the synthetic example from the repository folder:

```bash
msianalyzer run-batch examples/emast/synthetic_example.json
```

![Repeat lengths of the synthetic example](examples/emast/example_figure.png)

Then use your own reads:

1. Make a folder for the patient. Copy [examples/emast_marker.json](examples/emast_marker.json) into it and **rename the copy to `my_markers.json`**. The file holds the primers, settings and hg38 positions of D20S82, D20S85, D9S242, MYCL1 and D8S321.
2. Copy the folder `examples/emast/refs` too, so that you have `emast/refs` next to `my_markers.json`.
3. For each marker you use, write your FASTQ files (or a folder with FASTQ files) under `samples` and change `"enabled"` to `true`.
4. In this folder, check the file, then run it:

```bash
msianalyzer check my_markers.json
msianalyzer run-batch my_markers.json

# Change an engine v2 setting for one run
msianalyzer run-marker D20S82 my_markers.json --set min_depth=100
```

The results are in the folder `output`, named after marker and date. A second run on the same day replaces the first, so use one folder per patient.

The [EMAST guide](docs/EMAST_GUIDE.md) explains how to choose or design a marker, what the settings do, how to read every output file, and what the numbers do not tell you.

## Citation

If you use this software, please cite: 

Zhai T, Cheong A, Laverty DJ, Nagel ZD. MSIanalyzer: Targeted Nanopore Sequencing Enables Single Nucleotide Resolution Analysis of Microsatellite Instability Diversity. *J Mol Biol* 2026;438(15):169812. https://doi.org/10.1016/j.jmb.2026.169812

Preprint: Ting Zhai, Daniel J. Laverty, Zachary D. Nagel (2025). MSIanalyzer: Targeted Nanopore Sequencing Enables Single Nucleotide Resolution Analysis of Microsatellite Instability Diversity. *bioRxiv* 2025.06.26.661510. https://doi.org/10.1101/2025.06.26.661510

The article describes MSI analysis. If you use engine v2, please also state the software version and that engine v2 was used.
