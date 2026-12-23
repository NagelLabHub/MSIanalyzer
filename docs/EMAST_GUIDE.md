# EMAST guide

This guide is for lab scientists. You do not need to write code.

EMAST stands for "elevated microsatellite alterations at selected tetranucleotide repeats". The markers are repeats with a unit of 4 bases, such as AAAG. MSIanalyzer measures them with **engine v2**.

> **Please read first.** Engine v2 has only been tested on synthetic reads, made by a computer. It has not yet been tested on real EMAST samples. It reports repeat lengths. It does not say whether a tumor is stable or unstable. Do not use it for clinical decisions.

**Contents:** [What you need](#1-what-you-need) · [Choose or design a marker](#2-choose-or-design-a-marker) · [Run it](#3-run-it) · [Settings](#4-settings) · [Read the output](#5-read-the-output) · [What the numbers do not tell you](#6-what-the-numbers-do-not-tell-you) · [Common problems](#7-common-problems)

## 1. What you need

| Item | Details |
|---|---|
| Primers | Both PCR primers, 5' to 3'. Leave out tails and barcodes: write only the part that binds the DNA |
| Repeat unit | For example AAAG. Every way to write it (AAGA, CTTT, ...) gives the same length |
| Reference sequence | The sequence of the PCR product from primer to primer, for example from hg38. It may be longer. Either strand works |
| Reads | FASTQ files of nanopore reads that cover the whole PCR product (`.fastq`, `.fq`, also zipped as `.gz`). One file, several files or a folder per sample |
| A matched normal sample | List it first. The other samples are compared with it |

**Do not trim the primers from the reads.** For some markers the software needs them (see section 2).

**How many reads?** At least 50 measured reads per sample, and at least 200 for MYCL1. If only some of the reads have changed, as in most tumor samples, you need more:

| Share of the reads that changed by one unit | Measured reads needed in each sample |
|---|---|
| 50% | 50 |
| 30% | 100 |
| 20% | 200 |
| 10% | 500 |

With these numbers, the change stood out from chance in 9 to 10 of 10 simulated comparisons (reads of Q20, average of the five markers in section 2, three models of sequencing errors). A new length that is far from the others is easier to see: 200 reads were enough when 10% of the reads were 8 bp longer.

Many people have two normal alleles of different length. In a tumor, one of them can be lost in a part of the cells. When the share of one allele fell from 50% to 20%, 100 reads per sample were enough. A fall from 50% to 35% needed 500 reads; with 200 reads it stood out in 7 of 10 comparisons.

**How good must the reads be?** An average quality of Q20 or better is recommended. Q20 means 1 error in 100 bases. The table shows how often the most common length was right in our simulated samples.

| Read quality | D20S82, D20S85, D9S242, D8S321: 50 reads | The same: 200 reads | MYCL1 (the longest): 50 reads | MYCL1: 200 reads |
|---|---|---|---|---|
| Q25 | 100% | 100% | 100% | 100% |
| Q20 | 95% to 100% | more than 99% | 80% to 99% | 98% to 100% |
| Q18 | 74% to 100% | 91% to 100% | 56% to 94% | 66% to 100% |
| Q15 | 29% to 91% | 23% to 100% | 16% to 57% | 7% to 76% |

The ranges come from three simple models of sequencing errors. Real reads will differ, and alleles longer than hg38 are less certain, so treat the table as a rough guide. When a result is doubtful, the software writes a note next to it (see section 5).

## 2. Choose or design a marker

### Markers that are ready to use

The file [examples/emast_marker.json](../examples/emast_marker.json) holds five EMAST markers that are often used in colorectal cancer studies. Their primers come from published papers and match hg38 without a mismatch.

| Marker | Repeat in hg38 | What to know |
|---|---|---|
| D20S82 | 96 bp | Good first choice. Enough unique sequence on both sides |
| D20S85 | 70 bp | Only 7 bases between the repeat and one primer. Keep the primers in the reads |
| D9S242 | 75 bp | Only 4 bases between the repeat and one primer. Keep the primers in the reads |
| MYCL1 | 102 bp | An AAAAG repeat lies beside the AAAG repeat. Both are measured together. Aim for 200 reads or more. Keep the primers in the reads |
| D8S321 | 74 bp | An AAAAG repeat lies beside the AAAG repeat. Both are measured together |

Good to know:

- For MYCL1 and D8S321, a change of 4 bp points to the AAAG repeat and a change of 5 bp to the AAAAG repeat.
- The hg38 length is only one of many normal lengths. For D20S85 and D20S82, most people have a shorter repeat than hg38. For D8S321, most have a longer one. **Compare the tumor with the normal sample, not with hg38.**
- There is no agreed EMAST panel and no agreed cut-off. Many papers call a tumor EMAST-positive when 2 or more of 5 markers have changed. MSIanalyzer does not make this call.

### Designing your own marker

The software finds the repeat by looking for the known sequence on each side of it. We call these two pieces **anchors**. Each anchor is normally 25 bases long.

- **Best: at least 25 bases between each primer and the repeat.** Then both anchors are real genomic sequence.
- **Fewer than 25 bases** still works. The anchor then reaches into the primer, so primers must stay in the reads. A shorter anchor can help, see below.
- **Fewer than 15 bases, counting the primer,** is refused. Move the primer.
- **The sequence beside the repeat should be ordinary and unique.** Avoid places where the repeat is followed by more repeats, or by a long run of one base such as AAAAAAAAAA. Nanopore often miscounts such runs.
- **Keep the PCR product short enough** that most reads cover it from end to end.
- **Check your primers** for common variants and for other places in the genome where they bind. MSIanalyzer does not check this.

**Why does the template use 18 bases for D20S85, D9S242 and MYCL1?** One anchor of these markers reaches into a primer, and reads often lose a few bases at their ends. In simulated tests (Q20) with 25 bases, reads that had lost 5 bases at this end were nearly all dropped. With 18 bases, at least 97% of them were kept, and the lengths were as good as before. Do not go lower: with 15 bases, more broken reads of D9S242 and MYCL1 were measured by mistake. **For your own marker, `msianalyzer check` tells you when an anchor lies at the end of the PCR product. It names a smaller `anchor_len` that works for this marker, or tells you to move the primer if there is none.**

**Are wrong reads measured by mistake?** Rarely. With the settings of the template, 2 of 135,000 simulated broken or unrelated reads were measured.

## 3. Run it

### In the browser (no installation)

Open [notebooks/EMAST_quickstart.ipynb](../notebooks/EMAST_quickstart.ipynb) in Google Colab. Run it once with the example. Then choose "Use my own files".

Colab runs on Google's computers. Check that your rules for patient data allow you to upload the files there.

### On your computer

1. Make a folder for the patient. Copy `examples/emast_marker.json` into it and **rename the copy to `my_markers.json`**.
2. Copy the folder `examples/emast/refs` as well, so that you have `emast/refs` next to `my_markers.json`.
3. Open `my_markers.json` in a plain text editor. For each marker you want to use:
   - write your files under `samples`. The first sample is the one the others are compared with,
   - change `"enabled": false` to `"enabled": true`.
4. Go to this folder in the terminal and check the file. This measures nothing and shows any problem:

   ```bash
   msianalyzer check my_markers.json
   ```
5. Run all markers that are switched on:

   ```bash
   msianalyzer run-batch my_markers.json
   ```

The results are in the folder `output`.

**Use one folder per patient.** The results folder is named after the marker and the date. A second run on the same day replaces the first one. If you want all patients in one folder, give the markers a name per patient, for example `"D20S82_P01"` and `"D20S82_P02"`.

### What a marker looks like in the file

```json
"D20S82": {
  "engine": "v2",
  "enabled": true,
  "motif": "AAAG",
  "seq1": "GCCTTGATCACACCACTACA",
  "seq2": "GTGGTCACTAAAGTTTCTGCT",
  "reference": "emast/refs/D20S82.fa",
  "repeat_region": [81, 176],
  "samples": {
    "Normal": "reads/normal.fastq",
    "Tumor": ["reads/tumor_run1.fastq", "reads/tumor_run2.fastq.gz"],
    "Metastasis": "fastq_pass/barcode03"
  },
  "settings": { "min_depth": 100 }
}
```

| Entry | Meaning |
|---|---|
| `engine` | `"v2"` for EMAST markers. Without this entry the marker runs on engine v1 |
| `enabled` | `false` = skip this marker |
| `motif` | The repeat unit |
| `seq1`, `seq2` | The two primers |
| `reference` | A FASTA file with one sequence that contains both primers. Or use `reference_seq` and write the sequence itself, on one line and without its title |
| `repeat_region` | Optional. First and last base of the repeat in the reference, counted from 1. Without it the software finds the repeat itself, and `check` shows the place it found. Give it when you want to measure two neighbouring repeats together, or when the software picks the wrong stretch. MYCL1 and D8S321 need it |
| `samples` | Name of each sample, with its file, a list of files, or a folder. All FASTQ files directly in a folder are used |
| `settings` | Optional. See the next section |
| `source`, `note` | Your own remarks. The software ignores them, and every name that starts with `_` |

- Every entry except the last one in a block ends with a comma. If something is wrong, `msianalyzer check` names the line.
- Write paths with `/`, also on Windows: `C:/data/normal.fastq`.
- A misspelled entry stops the run, so that a typing mistake cannot change a result unnoticed.

## 4. Settings

Most users can leave all settings as they are. Write `"auto"`, or leave the setting out, to use the default.

| Setting | Default | Meaning | When to change it |
|---|---|---|---|
| `anchor_len` | 25 | Bases of known sequence used on each side of the repeat (15 to 40) | Follow the advice of `msianalyzer check`. A smaller value (18 or more) keeps more reads when a primer is close to the repeat. A larger value helps when an anchor fits a second place, but only if both primers are far enough from the repeat |
| `max_edits` | 12% of `anchor_len` (3 of 25, 2 of 18) | Differences allowed in each anchor | Better not. With more differences, an anchor can fit inside the repeat, and the length is wrong. Never use more than 4 with 25 bases. The software refuses values that are too high for a marker, for example 5 for MYCL1. If reads end inside a primer, use a smaller `anchor_len` instead |
| `min_read_q` | 0 (off) | Drops reads with a lower average quality | Set it to 15 or more if many reads are poor |
| `max_tract_bp` | 4 times the reference repeat, or 200 bp more than it, whichever is larger | Drops longer results as errors | Raise it only if you expect very long repeats |
| `min_depth` | 50 | Samples with fewer measured reads are marked "low depth" | Raise it to be stricter. The template uses 200 for MYCL1 |
| `min_reads` | 5 | Lengths seen in fewer reads are marked "low support". They stay in the tables | Raise it for samples with many reads |

You can set them for one marker (inside the marker, as above), for all markers (`"settings"` at the top of the file), or for one run:

```bash
msianalyzer run-marker D20S82 my_markers.json --set min_depth=100 --set anchor_len=30
```

The command line wins over the marker, and the marker wins over the top of the file.

## 5. Read the output

Each marker gets its own folder, for example `output/D20S82_v2_01-31-27`. All `.csv` files open in Excel.

**Words used in all files**

- **bp**: length in bases.
- **Units**: length divided by the size of the repeat unit. `15` means 15 units. `15+1bp` means 15 units and 1 extra base.
- **Measured reads**: reads in which both anchors were found. All percentages are percentages of the measured reads.

### Start with the figure: `lengths_<marker>.png`

![Example figure](../examples/emast/example_figure.png)

- Each panel is one sample. The bars show how many reads have each length.
- The dark bar is the most common length.
- The dashed line is the length in the reference sequence.
- The thin outline is the first sample, drawn again so that you can see what has changed.

This example uses synthetic reads. In the tumor, 30% of the reads were made 4 bp shorter and 20% were made 8 bp longer. You can see both groups, although the most common length is the same as in the normal sample.

**Small bars 1 or 2 bp beside a high bar are normal.** They are mostly sequencing errors. At Q20, about half of the reads of a 96 bp repeat have exactly the right length. A real change of an EMAST marker is normally one or more whole units: 4, 8 or 12 bp.

`lengths_<marker>.svg` is the same figure for editing.

### `samples_<marker>.csv`: one row per sample

| Column | Meaning |
|---|---|
| `sample` | Sample name |
| `total_reads`, `measured_reads`, `percent_measured` | Reads in the files, and how many could be measured |
| `most_common_bp`, `most_common_units`, `most_common_percent` | The length seen in most reads, and its share |
| `second_bp`, `second_units`, `second_percent` | The next most common length. It is often a neighbour of the first (1 bp away) and then only sequencing error. It is not a second allele by itself |
| `median_bp` | Median length |
| `mean_quality` | Average quality of the measured reads, calculated from their error rates |
| `percent_ambiguous` | Share of reads in which a base beside the repeat could belong to the repeat or not (see below) |
| `structure` | Sequence of the most common length. `[AAAG]7 AACG [AAAG]7` means 7 units, one changed unit, 7 units |
| `notes` | Reasons to be careful (see below) |
| `dropped_...` | Number of reads dropped, one column per reason (see below) |

**What the notes mean**

| Note | What to do |
|---|---|
| "low depth" | Too few measured reads. Sequence more, or look at why reads were dropped |
| "low read quality (Q14.5): the most common length may be off by 1 bp or more" | The average quality is below Q18. Use better reads |
| "95 and 96 bp are almost equally common: the reads do not show which is right" | Do not rely on a shift of 1 bp. Use more or better reads |
| "92 and 96 bp are almost equally common" | One unit apart: this can be two alleles, or a changed group of reads. Look at the figure |
| "too few reads to tell whether 95 or 96 bp is the most common length" | Use more reads |
| "tie: ... bp are equally common" | Two or more lengths share first place. Look at the figure |
| "most reads are ambiguous: there may be a 1 bp change right beside the repeat, so the length may be off by 1 to 3 bp" | See the next paragraph |
| "most reads were dropped, mainly ..." | Look up the reason in the next table |
| "45 more reads (23%) could be measured with anchor_len 18" | A primer is close to the repeat, and many reads lost a few bases at this end. The software has tried the smaller value on the dropped reads. Set it for this marker and run again, with the same value for all samples. The percentage is the share of these reads among all reads that would then be measured. If the note says "without your max_edits", remove your `max_edits` setting as well |
| "reads that are also in ...", "repeated reads" | The same reads were given twice. Check your files |

**How many ambiguous reads are normal?** It depends on the marker and on the read quality. For the five markers it was 1% to 13% at Q20 and 2% to 32% at Q15 in simulated reads. Beside a run of 6 to 12 identical bases it was up to 42% at Q20 and up to 70% at Q15. If 70% or more are ambiguous in reads of Q18 or better, a base was probably lost or gained right beside the repeat. The length may then be off by 1 to 3 bp. This can happen in D20S85, D9S242 and D8S321.

**Why reads are dropped**

| Reason | Meaning | What to do if there are many |
|---|---|---|
| `empty` | The read has no bases | Copy the file again |
| `low_quality` | Below `min_read_q` | Lower `min_read_q` |
| `no_anchors` | Neither anchor was found | Usually reads of another marker or by-products. Check that the file belongs to this marker. If both primers are close to the repeat, reads that lost a few bases at both ends are also found here: use the `anchor_len` that `msianalyzer check` suggests |
| `no_left_anchor` | The sequence on the `seq1` side was not found | Reads may be too short, or primers were trimmed. See section 7 |
| `no_right_anchor` | The sequence on the `seq2` side was not found | As above |
| `wrong_order` | Both were found, but not in an order that fits | A few are normal. Many: check primers and reference |
| `multiple_copies` | Two PCR products joined in one read, also if one of them is broken | A few are normal. Many: check the library preparation |
| `too_long` | Longer than `max_tract_bp` | Raise `max_tract_bp` only if such lengths are possible |

### `lengths_<marker>.csv`: one row per length

| Column | Meaning |
|---|---|
| `length_bp`, `units` | The length |
| `diff_from_reference_bp` | Difference from the reference sequence |
| `reads_<sample>`, `percent_<sample>` | Reads with this length, and their share |
| `forward_<sample>`, `reverse_<sample>` | The same reads by strand. A length seen on one strand only is suspicious |
| `diff_<sample>_vs_<first sample>` | Difference in share from the first sample, in percentage points |
| `low_support` | "yes" if no sample has at least `min_reads` reads with this length |

### `comparison_<marker>.csv`: every other sample against the first

| Column | Meaning |
|---|---|
| `sample`, `compared_with` | The two samples |
| `most_common_bp`, `most_common_bp_first_sample` | Their most common lengths |
| `shift_bp`, `shift_units` | The difference between these two. 0.25 units = 1 bp for a 4-base unit |
| `mean_bp`, `mean_bp_first_sample`, `mean_difference_bp` | Average lengths and their difference |
| `clearest_gain_bp`, `clearest_gain_units` | The length whose share grew most clearly |
| `clearest_gain_percent`, `clearest_gain_percent_first_sample`, `clearest_gain_points` | The share of this length in both samples, and the difference in percentage points |
| `chance_gain_points` | The gain at this length that two samples **without** any difference can reach by chance with these numbers of reads |
| `balance_bp` | The balance of shorter and longer reads: the two samples differ most in the share of reads that are this long **or shorter** |
| `balance_percent`, `balance_percent_first_sample`, `balance_points` | This share in both samples, and the difference. A positive number means more short reads than in the first sample, a negative number more long reads |
| `chance_balance_points` | The difference, up or down, that two samples without any difference can reach by chance |
| `measured_reads`, `measured_reads_first_sample` | Reads behind the numbers |
| `notes` | Reasons to be careful, such as "low depth", "most common length uncertain" or "different read quality" |

The columns from `clearest_gain_bp` to `chance_balance_points` are blank when every length has the same share in both samples.

This table describes. It gives no p-value and no stable/unstable call.

- **A shift of 0 does not mean "no change".** If fewer than half of the reads have changed, the most common length often stays the same. Look at the clearest gain, the balance and the figure.
- **Compare the clearest gain with `chance_gain_points`.** Two samples always differ a little. In our example the share of 104 bp grew by 13.0 points, and chance explains up to 5.8. So this gain is more than chance.
- **Is the length new, or was it already there?** Compare `clearest_gain_percent_first_sample` with `clearest_gain_percent`. In our example, 104 bp rose from 0% to 13%: a new length. A rise from 30% to 40% means that a length of the first sample became more common. This happens, for example, when the other allele is lost in a part of the cells.
- **Look at the balance too.** The clearest gain looks at one length at a time. When one of two alleles becomes rarer, the change is spread over several lengths, and each of them changes only a little. The balance adds them up. In our example, 3% of the reads of the normal sample are 93 bp or shorter, and 26% of those of the tumor. This is a difference of 23.1 points, and chance explains up to 8.4. It shows the reads of 92 bp, which the clearest gain does not name.
- **"Clearest" is not always "largest".** The share of a common length varies more by chance than the share of a rare one. So the software takes the length whose gain is hardest to explain by chance. In our example the share of 92 bp grew by 14.0 points, a little more than 104 bp, but no read of the normal sample had 104 bp. Only one length is named here. Look at the figure for the others. (To see what chance can do, the software mixes the reads of both samples and splits them again 1,000 times. In 95 of 100 splits, both the clearest gain and the balance stay at or below their limits.)
- **"clearest gain is within the range expected by chance" does not mean that the samples are the same.** With few reads, a small change stays hidden. With 50 reads per sample, a change of one unit in 10% of the reads stood out in only 1 or 2 of 10 simulated comparisons. The table in section 1 shows how many reads you need. If the note goes on with "but the balance of shorter and longer reads is not", the samples do differ by more than chance: look at the balance.
- **A difference above chance is not proof of a change in the tumor.** "Chance" only means which reads happened to be sequenced. Two PCRs of the same DNA can also differ, because PCR itself adds or loses units. If you can, repeat the PCR of the normal sample and compare the two.
- **Different read quality alone can cause a difference.** With 200 reads per sample, Q25 against Q20 did so in more than 9 of 10 simulated comparisons, and Q20 against Q18 in 3 to 5 of 10. Such a gain usually lies at the most common length or 1 to 3 bp beside it, and only rarely a whole unit away. Compare samples of similar quality, best from the same run. The more reads you have, the smaller the difference that matters. The software writes a note when the qualities differ by about 2 (50 reads per sample), 1 (200 reads) or 0.5 (1,000 reads). Smaller differences can still have an effect.

### `interruptions_<marker>.csv`: units that differ from the repeat unit

| Column | Meaning |
|---|---|
| `sample` | Sample name |
| `unit_position` | Position of the unit, counted from the `seq1` side. It moves when units before it are lost or gained |
| `type` | "changed base", "missing bases" or "extra bases" |
| `sequence` | What was read instead of the repeat unit |
| `reads`, `percent` | How many measured reads have it |
| `in_reference` | "yes" if the reference sequence has the same interruption |
| `low_support` | "yes" if fewer than `min_reads` reads have it |

Sequencing errors also appear here. They are spread over many positions, each in few reads. A real interruption is seen in a large share of the reads.

### `reads_<marker>.csv`: one row per read

| Column | Meaning |
|---|---|
| `read_id`, `sample` | Name of the read and its sample |
| `result` | "used", or the reason why the read was dropped |
| `strand` | "Forward" = the read runs from `seq1` to `seq2`. "Reverted" = the other way. "Unmatched" = unknown |
| `tract_bp`, `units`, `whole_units`, `extra_bp` | Length of the repeat in this read |
| `perfect_units`, `interrupted_units`, `purity` | Units that match the repeat unit, units that do not, and the share of perfect units |
| `left_edits`, `right_edits` | Differences between the read and each anchor |
| `ambiguous` | "yes" if a base beside the repeat could belong to the repeat or not |
| `mean_quality` | Average quality of the read |

### `run_parameters.json`

A record of the run: version, date, command, settings, primers, reference, place of the repeat (`repeat_region_in_reference`) and input files. Keep it with your results. It helps you to repeat the analysis and to write your methods section.

## 6. What the numbers do not tell you

- **Not whether a tumor is unstable.** There is no stable/unstable call and no p-value.
- **Not a genotype.** Two groups of reads can be two normal alleles. Compare with the matched normal sample.
- **Not which cells carry the change.** Tumor samples contain normal cells, and the percentages depend on this. PCR may also copy short alleles better than long ones.
- **Not the cause of a small shift.** PCR itself adds or loses units in some molecules.
- **A missing allele is not proof of a loss.** A variant under a primer can keep one allele from being copied. For D9S242, about 3% of alleles carry a variant at the last base of the first primer.
- **Changes of 1 bp are hard to see.** In our synthetic example (Q20, 96 bp repeat), about 20% of the reads of the unchanged normal sample are 1 bp too long and about 20% are 1 bp too short, only because of sequencing errors. A small group of reads with a real 1 bp change is hidden by this. Better reads (Q25 or more) help. A 1 bp change right beside a run of the same base cannot be placed: it can lie in the repeat or beside it.
- **Not the fragment size.** The numbers are the length of the repeat only. Sizes from capillary electrophoresis cover the whole PCR product. Compare differences, not absolute sizes.

## 7. Common problems

Run `msianalyzer check my_markers.json` first. It finds most problems, and the messages say what to do. "Ready" means that the marker, its settings and the first read of every file are fine.

| Message or problem | Likely cause | What to do |
|---|---|---|
| "Config file not found" | The copied template still has its old name, or you are in another folder | Rename the copy to `my_markers.json`, and go to its folder first |
| "typing mistake at or just before line ..." | A missing or extra comma, curly quotes, a sequence on several lines, or a Windows path with `\` | Look at this line and the line above it |
| "file not found" | Wrong name or folder | Files are looked for next to the JSON file first, then in the current folder. Or write the full path |
| "Nothing was run: all markers are switched off." | `enabled` is still `false` | Change it to `true` |
| "was not found in the reference" | Typing mistake in a primer, a primer written with its tail, or the reference is too short | Leave out tails and barcodes. Use a reference that reaches from primer to primer |
| "Both primers point the same way" | `seq2` was copied from the same strand as `seq1` | Use the reverse complement of `seq2`. The message shows it |
| "No repeat of ..." | Wrong repeat unit or wrong reference | Check both. Or give `repeat_region` |
| "max_edits can be at most ..." | `max_edits` is too high for this marker. The limit depends on `anchor_len` and on the marker | Remove the setting |
| "hold the same reads" | The same reads were given for two samples | Correct the file names. Nothing was written |
| "reads could be measured" | The reads belong to another marker, or were trimmed | Check the files. The message names the main reason |
| Many reads dropped as `no_left_anchor` or `no_right_anchor` | Primers were trimmed, reads end early, or many people carry a variant beside the repeat | Use untrimmed reads. If a primer is close to the repeat, use the `anchor_len` that `msianalyzer check` suggests. If it says that a smaller value does not help, move the primer. Leave `max_edits` as it is |
| Many reads dropped as `no_anchors` | The file holds several markers | Normal if you pooled the markers. The reads of the other markers are not measured |
| Broad peaks without a clear highest bar | Low read quality, or a long repeat | Use better reads (Q20 or more) or more reads. Try `min_read_q` 15 |
| "already holds results of an earlier run from today" | Second run on the same day | The earlier results are replaced. To keep both, use one folder or one marker name per patient |
| "no read has the ID ..." | `group_map` does not fit the read names | List the files under `samples` instead. Then read names do not matter |
| "is a run of one base" | An MSI marker such as BAT25 | Use engine v1: write `"engine": "v1"` |

These messages say themselves what to do: "is a word processor document", "There is no entry called ...", "looks like an engine v2 marker", "cannot be used, because of the ...", "fits better", "too little sequence between the ...", "cannot be told from the repeat", "The figure cannot show ...", "cannot write ...".

**Warnings (⚠️) do not stop the run.** They tell you where a marker is weak. These lines are normal for the markers of the template, and you do not need to change anything:

- D20S85, D9S242 and MYCL1: "Settings that differ from the default: anchor_len = 18". The value 18 comes with the template (see section 2).
- D9S242 and MYCL1: "The left anchor looks like the repeat itself".
- D20S85: "The bases right after the repeat are a run of 3 x T".
- D8S321: "The right anchor fits a second place in the PCR product nearly as well".

If you see such a warning for your own marker, some reads may be measured at the wrong place. Follow the advice in the message.

**Still stuck?** Open an issue at <https://github.com/NagelLabHub/MSIanalyzer/issues>. Add the message and the file `run_parameters.json`. It contains file and sample names, so remove anything that could identify a patient.
