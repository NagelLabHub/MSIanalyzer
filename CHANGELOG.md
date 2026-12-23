# Changelog

## 2.0.0 (December 23, 2026)

### Added

- **Engine v2**, a second engine for EMAST (tetranucleotide repeats such as AAAG) and other user-defined repeats with units of 2 to 6 bases. It measures the repeat length of every read between the reference sequences on both sides of the repeat. A marker uses it when its config says `"engine": "v2"`. It reports lengths only: no genotype and no stable/unstable call. **It has been tested on synthetic reads only, not yet on real EMAST samples.**
- Settings for engine v2, in the config file or on the command line with `--set name=value`.
- `msianalyzer check CONFIG`: checks a config file without running it: primers, repeat, settings and the first read of every file. For your own markers it suggests a better `anchor_len` when a primer is close to the repeat.
- Engine v2 compares each sample with the first one in two ways: the length whose share grew most clearly, and the balance of shorter and longer reads, which also shows when one of two alleles becomes rarer. For both it shows how large a difference can be by chance (`chance_gain_points`, `chance_balance_points`). It writes a note when a result is weak, for example after low read quality. It stops when two samples hold the same reads.
- A file `run_parameters.json` in every engine v2 output folder. It records the version, settings, primers, reference and input files.
- `examples/emast_marker.json`: primers, hg38 positions and recommended settings of the EMAST markers D20S82, D20S85, D9S242, MYCL1 and D8S321. Add your own FASTQ files to use it.
- A synthetic EMAST example in `examples/emast`, the notebook `notebooks/EMAST_quickstart.ipynb`, and the guide `docs/EMAST_GUIDE.md`.

### Unchanged

- **Engine v1**, the original MSIanalyzer engine for MSI, gives the same results as before. Tests compare it with results saved from the earlier code. It stays the default: config files without an `engine` entry run as they did.
- Commands, options, folder names, file names and columns of engine v1.

### Changed

- Messages about the input are easier to read, for example for an empty FASTQ file, a blank primer, a missing file or an unknown name after `--outcomes`. If the input of one marker cannot be used, `run-batch` goes on with the other markers and names the ones that gave no result.
- Sample labels in `group_map` that are numbers now also work with `--run-tests`.
- Signs that a terminal cannot show are printed as `?` instead of stopping the program.
- Entries of `markers` whose name starts with `_` count as remarks and are skipped. A complete engine v1 marker with such a name still runs, unless the file uses engine v2.
- Engine v1 prints one line about engine v2 when a marker has a repeat unit of 4 or more bases and no `engine` entry.
- The citation now points to the published article (J Mol Biol 2026;438(15):169812).

## Earlier versions

See the [commit history](https://github.com/NagelLabHub/MSIanalyzer/commits/main).
