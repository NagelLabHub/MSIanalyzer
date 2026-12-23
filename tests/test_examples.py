"""The EMAST template, the synthetic example, the notebook and the guide work as shipped."""
import json
import re
import runpy
import shutil
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from motif_pipeline.config import load_config, resolve_v2
from motif_pipeline.pipeline.cli import app
from motif_pipeline.tract.pipeline import check_v2_marker

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
NOTEBOOK = ROOT / "notebooks" / "EMAST_quickstart.ipynb"
MARKERS = ["D20S82", "D20S85", "D9S242", "MYCL1", "D8S321"]
# Repeat in the hg38 sequence, read from seq1 to seq2
STRUCTURES = {
    "D20S82": (96, "[AAAG]3 AA [AAAG]18 GG [AAAG]2"),
    "D20S85": (70, "[CTTT]14 CT [CTTT]3"),
    "D9S242": (75, "[CTTT]15 CTT [CTTT]3"),
    "MYCL1": (102, "[AAAG]13 AAAAG AAAAG AAAAA [AAAG]1 AAAAG AAAAG AAAAG AAA [AAAG]1 AAAAG AAAA"),
    "D8S321": (74, "[AAAG]10 AAAAG AAAAG AAAAG AAAAG [AAAG]1 AA [AAAG]2"),
}
# Settings that differ from the defaults: a shorter anchor where 25 bases would reach far into a primer
SETTINGS = {"D20S85": {"anchor_len": 18}, "D9S242": {"anchor_len": 18}, "MYCL1": {"anchor_len": 18, "min_depth": 200}}


def cli(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


# ---------------------------------------------------------------- template
def test_template_lists_the_five_markers_switched_off(folder):
    data = load_config(EXAMPLES / "emast_marker.json")
    assert list(data["markers"]) == MARKERS and data["schema_version"] == 2
    for name, cfg in data["markers"].items():
        assert cfg["settings"] == SETTINGS.get(name, {})
        assert cfg["engine"] == "v2" and cfg["enabled"] is False
        assert "hg38" in cfg["source"] and "doi:" in cfg["source"] and cfg["note"]
        assert all(name.startswith("YOUR_FOLDER/") for name in cfg["samples"].values())
    res = cli("run-batch", EXAMPLES / "emast_marker.json")
    assert res.exit_code == 0 and res.output.count('switched off ("enabled": false)') == 5 and not Path("output").exists()
    assert res.output.endswith('Nothing was run: all markers are switched off. Change "enabled" to true.\n')


@pytest.mark.parametrize("marker", MARKERS)
def test_template_markers_fit_their_reference(marker):
    cfg = load_config(EXAMPLES / "emast_marker.json")["markers"][marker]
    m = resolve_v2(marker, {**cfg, "samples": {}}, config_dir=EXAMPLES, require_samples=False)
    design = check_v2_marker(m)
    assert (design.ref_tract_bp, design.ref_structure) == STRUCTURES[marker]
    assert len(design.amplicon) == len(m.reference_seq)                 # the primers are the ends of the reference
    assert design.ref_region == tuple(cfg["repeat_region"])
    assert len(design.left_anchor) == len(design.right_anchor) == SETTINGS.get(marker, {}).get("anchor_len", 25)
    assert not [w for w in design.warnings if "differs from the reference" in w]


def test_template_works_once_files_are_named(folder):
    shutil.copytree(EXAMPLES / "emast" / "refs", "emast/refs")
    data = load_config(EXAMPLES / "emast_marker.json")
    data["markers"]["D20S82"]["enabled"] = True
    Path("my_markers.json").write_text(json.dumps(data))
    res = cli("run-batch", "my_markers.json")
    assert res.exit_code == 1 and "file not found: YOUR_FOLDER/D20S82_normal.fastq" in res.output
    data["markers"]["D20S82"]["samples"] = {s: str(EXAMPLES / f"emast/synthetic/synthetic_{s.lower()}_D20S82.fastq")
                                            for s in ("Normal", "Tumor")}
    Path("my_markers.json").write_text(json.dumps(data))
    res = cli("run-batch", "my_markers.json")
    assert res.exit_code == 0, res.output
    assert [p.name[:9] for p in Path("output").iterdir()] == ["D20S82_v2"]


# ---------------------------------------------------------------- synthetic example
def check_example_tables(out: Path):
    samples = pd.read_csv(out / "samples_D20S82_synthetic.csv").set_index("sample")
    assert list(samples["total_reads"]) == [300, 300] and samples["measured_reads"].min() >= 290
    assert set(samples["structure"]) == {"[AAAG]3 AA [AAAG]18 GG [AAAG]2"} and set(samples["most_common_bp"]) == {96}
    lengths = pd.read_csv(out / "lengths_D20S82_synthetic.csv").set_index("length_bp")
    gain = lengths["diff_Tumor_vs_Normal"].nlargest(2)
    assert sorted(gain.index) == [92, 104] and gain.min() > 10          # the two lengths that were put in


def test_synthetic_example_runs_with_one_command(folder):
    shutil.copytree(EXAMPLES, "examples")
    res = cli("run-batch", "examples/emast/synthetic_example.json")
    assert res.exit_code == 0, res.output
    check_example_tables(next(Path("output").glob("D20S82_synthetic_v2_*")))


def test_synthetic_reads_come_from_the_script(folder):
    script = runpy.run_path(str(EXAMPLES / "emast" / "make_synthetic_example.py"))
    script["main"](folder)
    shipped = sorted((EXAMPLES / "emast" / "synthetic").iterdir())
    assert [p.name for p in shipped] == ["synthetic_normal_D20S82.fastq", "synthetic_tumor_D20S82.fastq"]
    for path in shipped:
        # sequences only: quality values may differ in the last digit between numpy versions
        assert path.read_text().splitlines()[1::4] == (folder / path.name).read_text().splitlines()[1::4]
        assert path.read_text().startswith("@synthetic_")
    assert sum(p.stat().st_size for p in shipped) < 1_000_000


# ---------------------------------------------------------------- notebook
class Display:
    """Stands in for the notebook's display function and keeps what was shown."""
    def __init__(self):
        self.shown = []

    def modules(self):
        display = types.ModuleType("IPython.display")
        display.display = self.shown.append
        display.Image = lambda path, width=None: Path(path)
        ipython = types.ModuleType("IPython")
        ipython.version_info, ipython.get_ipython = (9, 0, 0), lambda: None         # matplotlib asks for these
        return {"IPython": ipython, "IPython.display": display}


def code_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    assert not any(c.get("outputs") or c.get("execution_count") for c in cells)         # saved without results
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def fill_in(cells, **values):
    """Change form fields, as a user does."""
    text = "\n\0".join(cells)
    for name, value in values.items():
        text, n = re.subn(rf"^{name} = .*?( #@param)", lambda m: f"{name} = {value!r}{m[1]}", text, flags=re.M)
        assert n == 1, name
    return text.split("\n\0")


def run_cells(cells, monkeypatch, skip=(), colab=None):
    shown = Display()
    for name, module in shown.modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    google = types.ModuleType("google")
    google.colab = types.ModuleType("google.colab")
    google.colab.files = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", google.colab if colab else None)
    state = {"__name__": "__main__"}
    for number, cell in enumerate(cells, 1):
        assert cell.startswith(f"#@title Step {number}.")
        if number not in skip:
            exec(compile(cell, f"step {number}", "exec"), state)
    return state, shown.shown


def steps(cells, state, *numbers):
    """Run some steps again in a session that is already open."""
    for number in numbers:
        exec(compile(cells[number - 1], f"step {number}", "exec"), state)


def test_notebook_runs_with_the_example(folder, monkeypatch, capsys):
    state, shown = run_cells(code_cells(), monkeypatch)
    out = Path(state["result"]["out_dir"])
    check_example_tables(out)
    assert [type(x).__name__ for x in shown[:3]] == ["DataFrame"] * 3 and shown[3].name == "lengths_D20S82_synthetic.png"
    assert Path(f"{out.name}.zip").exists()
    printed = capsys.readouterr().out
    assert "❌" not in printed and "MARKER D20S82_synthetic, measured on 20" in printed
    assert "  Tumor: synthetic/synthetic_tumor_D20S82.fastq\n" in printed
    for path in (EXAMPLES / "emast" / "synthetic").iterdir():           # the same reads as in the repository
        assert (Path("synthetic") / path.name).read_text().splitlines()[1::4] == path.read_text().splitlines()[1::4]


def test_notebook_markers_are_those_of_the_template():
    state = {}
    exec(code_cells()[1], state)
    template = load_config(EXAMPLES / "emast_marker.json")["markers"]
    assert list(state["EMAST"]) == MARKERS
    for name, cfg in state["EMAST"].items():
        reference = "".join((EXAMPLES / template[name]["reference"]).read_text().splitlines()[1:])
        assert cfg == {**{k: template[name][k] for k in ("motif", "seq1", "seq2", "repeat_region", "settings")}, "reference_seq": reference}
        assert f'"{name}"' in code_cells()[1].split("#@param")[2]       # offered in the menu


class Colab:
    """Stands in for google.colab.files: hands out one upload per call and saves it, as Colab does."""
    def __init__(self, *uploads):
        self.uploads, self.downloaded = list(uploads), []

    def upload(self):
        files = self.uploads.pop(0)
        for name, content in files.items():
            Path(name).write_bytes(content)
        return files

    def download(self, path):
        self.downloaded.append(Path(path).name)


def test_notebook_with_uploaded_files_and_a_custom_marker(folder, monkeypatch, capsys):
    normal, tumor = ((EXAMPLES / f"emast/synthetic/synthetic_{s}_D20S82.fastq").read_bytes() for s in ("normal", "tumor"))
    colab = Colab({"reads.fastq": normal}, {"reads.fastq": tumor})      # the same file name for both samples
    template = load_config(EXAMPLES / "emast_marker.json")["markers"]["D20S82"]
    reference = (EXAMPLES / template["reference"]).read_text().split("\n", 1)[1]
    cells = fill_in(code_cells(), data="Use my own files", marker="Custom", sample_names="N1, T1", custom_name="Mine",
                    primer_1=template["seq1"].lower(), primer_2=template["seq2"], repeat_unit="AAAG",
                    reference_sequence=reference.replace("\n", " "), repeat_start=81, repeat_end=176, min_depth="400")
    state, _ = run_cells(cells, monkeypatch, colab=colab)
    samples = state["result"]["samples"]
    assert list(samples["sample"]) == ["N1", "T1"] and list(samples["most_common_bp"]) == [96, 96]
    assert samples["notes"].str.contains("low depth").all()
    assert not Path("reads.fastq").exists() and colab.downloaded == [f"{Path(state['result']['out_dir']).name}.zip"]
    assert state["result"]["comparison"]["clearest_gain_bp"].tolist() == [104]


def test_notebook_never_shows_old_results(folder, monkeypatch, capsys):
    """After any change of the input, steps 8 and 9 wait until the reads were measured again."""
    normal, tumor = ((EXAMPLES / f"emast/synthetic/synthetic_{s}_D20S82.fastq").read_bytes() for s in ("normal", "tumor"))
    first, second = [{"n.fastq": normal}, {"t.fastq": tumor}], [{"n2.fastq": tumor}, {"t2.fastq": normal}]
    colab = Colab(*first, *second)
    cells = fill_in(code_cells(), data="Use my own files", patient_code="P01")
    state, shown = run_cells(cells, monkeypatch, colab=colab)
    assert Path(state["result"]["out_dir"]).name.startswith("D20S82_P01_v2_") and len(colab.downloaded) == 1
    before, results = len(shown), state["result"]
    for step in (2, 3, 4, 6):
        state["result"] = results
        steps(cells, state, step)
        assert state["result"] is None, step
    # the second patient: new files, but step 7 is forgotten
    state["result"] = results
    capsys.readouterr()
    steps(cells, state, 5, 6, 8, 9)
    assert capsys.readouterr().out.count("There are no results for the present input. Run steps 6 and 7 first.") == 2
    assert len(shown) == before and len(colab.downloaded) == 1
    steps(fill_in(cells, patient_code="P02"), state, 2)
    colab.uploads = second[:]
    steps(cells, state, 5, 6, 7, 8, 9)
    printed = capsys.readouterr().out
    assert "MARKER D20S82_P02, measured on 20" in printed and "  Normal: uploads/1/n2.fastq\n" in printed
    assert [name[:10] for name in colab.downloaded] == ["D20S82_P01", "D20S82_P02"]
    assert len({p.name for p in Path("output").iterdir()}) == 2         # both patients are kept


def test_notebook_uses_the_settings_of_the_marker_and_folders(folder, monkeypatch, capsys):
    from motif_pipeline.tract import simulate_reads, write_fastq
    cfg = load_config(EXAMPLES / "emast_marker.json")["markers"]["MYCL1"]
    design = check_v2_marker(resolve_v2("MYCL1", {**cfg, "samples": {}}, config_dir=EXAMPLES, require_samples=False))
    for seed, name in enumerate(("barcode01", "barcode02")):
        Path(name).mkdir()
        for part in "ab":
            write_fastq(simulate_reads("", design.amplicon, "", 30, seed=seed, name_prefix=f"{name}{part}"), Path(name, f"{part}.fastq"))
    own = dict(data="Use my own files", marker="MYCL1", paths="barcode01, barcode02")
    state, _ = run_cells(fill_in(code_cells(), **own), monkeypatch)
    record = json.loads(Path(state["result"]["out_dir"], "run_parameters.json").read_text())
    assert (record["settings"]["anchor_len"]["value"], record["settings"]["min_depth"]["value"]) == (18, 200)
    assert list(state["result"]["samples"]["total_reads"]) == [60, 60]
    state, _ = run_cells(fill_in(code_cells(), **own, anchor_len="25"), monkeypatch)        # step 4 wins
    record = json.loads(Path(state["result"]["out_dir"], "run_parameters.json").read_text())
    assert (record["settings"]["anchor_len"]["value"], record["settings"]["min_depth"]["value"]) == (25, 200)


def test_notebook_notices_the_same_file_for_both_samples(folder, monkeypatch, capsys):
    reads = (EXAMPLES / "emast/synthetic/synthetic_normal_D20S82.fastq").read_bytes()
    state, shown = run_cells(fill_in(code_cells(), data="Use my own files"), monkeypatch,
                             colab=Colab({"normal.fastq": reads}, {"tumor.fastq": reads}))
    printed = capsys.readouterr().out
    assert 'the samples "Normal" and "Tumor" hold the same reads' in printed and "uploads/2/tumor.fastq" in printed
    assert state["result"] is None and not shown and not Path("output").exists()


def test_notebook_explains_problems(folder, monkeypatch, capsys):
    cells = code_cells()
    # steps in the wrong order
    run_cells(cells, monkeypatch, skip=(6,))
    printed = capsys.readouterr().out
    assert "Go back to step 6" in printed and printed.count("Run steps 6 and 7 first") == 2
    # a custom marker without any entry
    state, _ = run_cells(fill_in(cells, data="Use my own files", marker="Custom"), monkeypatch)
    printed = capsys.readouterr().out
    assert "Uploading only works in Google Colab" in printed and '"motif" is blank' in printed and "red cross" in printed
    assert state["result"] is None and not Path("output").exists()
    # the FASTA title line was pasted too
    run_cells(fill_in(cells, data="Use my own files", marker="Custom", reference_sequence=">chr1 ACGT"), monkeypatch)
    assert "Paste the reference without its title" in capsys.readouterr().out
    # own files outside Colab: a wrong path, a wrong number of paths, then the right paths
    own = dict(data="Use my own files", marker="D20S82")
    run_cells(fill_in(cells, **own, paths="gone.fastq, away.fastq"), monkeypatch)
    assert "FASTQ file not found: gone.fastq" in capsys.readouterr().out
    run_cells(fill_in(cells, **own, paths="gone.fastq"), monkeypatch)
    assert "Sample names: 2. Paths: 1." in capsys.readouterr().out
    paths = [str(EXAMPLES / f"emast/synthetic/synthetic_{s}_D20S82.fastq") for s in ("normal", "tumor")]
    state, _ = run_cells(fill_in(cells, **own, paths=", ".join(paths)), monkeypatch)
    assert state["result"]["samples"]["measured_reads"].min() > 290 and Path(state["result"]["out_dir"]).name.startswith("D20S82_v2")


def test_notebook_after_a_new_session_or_out_of_order(folder, monkeypatch, capsys):
    cells = code_cells()
    run_cells(cells, monkeypatch, skip=(2,))                            # the session was restarted: step 2 is missing
    printed = capsys.readouterr().out
    assert printed.count("Run step 2 first, then this step again.") == 3 and "Go back to step 6" in printed
    for first in (7, 8, 9):                                             # a new session that starts at a later step
        run_cells(cells, monkeypatch, skip=range(1, first))
    printed = capsys.readouterr().out
    assert "Go back to step 6" in printed and printed.count("Run steps 6 and 7 first") == 5
    # settings of step 4 also count for the example
    state, _ = run_cells(fill_in(cells, min_depth="400"), monkeypatch)
    assert state["result"]["samples"]["notes"].str.contains("low depth").all()
    # step 2 once more after step 3: the custom marker keeps its name
    custom = fill_in(cells, data="Use my own files", marker="Custom", custom_name="Mine", patient_code="P1")
    state, _ = run_cells(custom, monkeypatch)
    steps(custom, state, 2)
    assert state["marker_name"] == "Mine_P1"
    # semicolons, and quotes around paths
    paths = [str(EXAMPLES / f"emast/synthetic/synthetic_{s}_D20S82.fastq") for s in ("normal", "tumor")]
    state, _ = run_cells(fill_in(cells, data="Use my own files", sample_names="Normal; Tumor",
                                 paths=f'"{paths[0]}"; \'{paths[1]}\' '), monkeypatch)
    assert list(state["result"]["samples"]["sample"]) == ["Normal", "Tumor"]


# ---------------------------------------------------------------- documents
def test_links_in_the_documents_exist():
    for doc in ("README.md", "CHANGELOG.md", "docs/EMAST_GUIDE.md"):
        text = (ROOT / doc).read_text(encoding="utf-8")
        for link in re.findall(r"\]\((?!https?://|#|mailto:)([^)#]+)", text):
            assert (ROOT / doc).parent.joinpath(link).exists(), f"{doc}: {link}"


def test_guide_explains_every_column_setting_and_drop_reason():
    from motif_pipeline.config import SETTING_NAMES
    from motif_pipeline.tract import report
    guide = (ROOT / "docs" / "EMAST_GUIDE.md").read_text(encoding="utf-8")
    names = [*SETTING_NAMES, *report.DROP_REASONS, *report.READ_COLUMNS, *report.COMPARISON_COLUMNS,
             *report.INTERRUPTION_COLUMNS, *(c for c in report.SAMPLE_COLUMNS if not c.startswith("dropped_")),
             "length_bp", "diff_from_reference_bp", "low_support"]
    assert not [n for n in dict.fromkeys(names) if f"`{n}`" not in guide]


def quoted_in(text, start, end, rows):
    """Messages in double quotes in the lines of one part of the guide, as patterns: "..." and numbers can be anything."""
    lines = [line for line in text.split(start)[1].split(end)[0].splitlines() if line.startswith(rows)]
    first_cells = [line.split(" | ")[0] if rows == "|" else line for line in lines]
    return {m: re.sub(r"(\\\.){3}|\d+(\\\.\d+)?", ".+", re.escape(m)) for cell in first_cells for m in re.findall(r'"(.+?)"(?=[ ,.]|$)', cell)}


def test_messages_quoted_in_the_guide_are_those_of_the_program(folder, monkeypatch):
    """Users search for the text they see, so the guide must quote what the program prints."""
    from motif_pipeline.tract import pipeline, plots, report
    shutil.copytree(EXAMPLES / "emast", "emast")
    monkeypatch.setattr(plots, "OTHER_FONTS", ())
    markers = load_config(EXAMPLES / "emast_marker.json")["markers"]
    normal, tumor = (f"emast/synthetic/synthetic_{s}_D20S82.fastq" for s in ("normal", "tumor"))
    good = {**markers["D20S82"], "enabled": True, "samples": {"Normal": normal, "Tumor": tumor}}
    shutil.copy(normal, "copy.fastq")
    Path("other.fastq").write_text("@r1\n" + "ACGTTGCA" * 30 + "\n+\n" + "I" * 240 + "\n")
    complement = str.maketrans("ACGT", "TGCA")
    printed = [cli("check", "no.json").output]

    def config(*drop, text=None, **changes):
        cfg = {k: v for k, v in {**good, **changes}.items() if k not in drop}
        Path("c.json").write_text(text or json.dumps({"schema_version": 2, "markers": {"D20S82": cfg}}), encoding="utf-8")

    def check(*drop, **changes):
        config(*drop, **changes)
        printed.append(cli("check", "c.json").output)

    def run(*drop, **changes):
        config(*drop, **changes)
        printed.append(cli("run-batch", "c.json").output)

    check(text='{"markers": {"A": {"seq1": "ACGT" "seq2": "ACGT"}}}')
    check(text="{\\rtf1 {}}")
    check(region=[81, 176])
    check("engine")
    check(samples={"Normal": "gone.fastq"})
    check(samples={"Normal": "folder/*.fastq"})
    check(seq1="ACGTTGCAACGGTTAACCGT")
    check(seq2=good["seq2"].translate(complement)[::-1])
    check("repeat_region", motif="ACGT")
    check(motif="AAG")
    check(motif="A")
    check("repeat_region", **{k: markers["D8S321"][k] for k in ("seq1", "seq2", "reference")})
    check(**{**markers["MYCL1"], "enabled": True, "samples": {}, "settings": {"max_edits": 5}})
    reference = "GATTACAGGCGT" + "AAAG" * 12 + "CTGACCTGATCGGATCTTGACCATGCATTGCAGGTCA"
    check("reference", "repeat_region", reference_seq=reference, seq1=reference[:12], seq2=reference[-20:].translate(complement)[::-1])
    for name in MARKERS:
        check(**{**markers[name], "enabled": True, "samples": {}})
    run(enabled=False)
    run(samples={"Normal": normal, "Tumor": "copy.fastq"})
    run(samples={"Normal": normal, "\U00016800": tumor})
    run(samples={"Normal": "other.fastq"})
    run("samples", fastq_files=[normal], group_map={"BC01": "Normal"})
    table = next(Path("output").rglob("samples_*.csv"))
    table.unlink()
    table.mkdir()                                                       # cannot be written, like a file open in Excel
    monkeypatch.setattr(pd.DataFrame, "to_csv", lambda self, path, **kw: (_ for _ in ()).throw(PermissionError(13, "", str(path))))
    run()
    guide = (ROOT / "docs" / "EMAST_GUIDE.md").read_text(encoding="utf-8")
    problems = {**quoted_in(guide, "## 7. Common problems", "**Warnings", "|"),
                **quoted_in(guide, "## 7. Common problems", "**Warnings", "These messages")}
    warnings = quoted_in(guide, "**Warnings", "If you see such a warning", "-")
    assert len(problems) >= 20 and len(warnings) == 4
    output = "\n".join(printed)
    assert not [m for m, pattern in {**problems, **warnings}.items() if not re.search(pattern, output)]

    # notes of the samples table
    notes = [pipeline._more_reads_note(45, 23.4, "anchor_len 18")]
    for ranked, quality, ambiguous in (([(95, 50), (96, 49)], 14.5, 0), ([(96, 50), (92, 49)], 20, 0), ([(96, 22), (95, 12)], 20, 0),
                                       ([(96, 20), (92, 20)], 20, 90)):
        notes += report._reliability_notes(ranked, quality, ambiguous, 4)
    code = "\n".join((ROOT / "motif_pipeline" / "tract" / f).read_text(encoding="utf-8") for f in ("report.py", "pipeline.py"))
    quoted = quoted_in(guide, "**What the notes mean**", "**How many", "|")
    assert len(quoted) == 11
    assert not [m for m, pattern in quoted.items() if not re.search(pattern, "\n".join(notes) + code)]
