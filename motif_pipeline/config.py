"""
Config files: reading them, choosing the engine of each marker, and checking the entries of engine v2 markers.

Engine v1 is the original MSIanalyzer engine. A marker without an "engine" entry runs engine v1, exactly as before.
Nothing in this file changes a value that engine v1 uses.
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

ENGINES = ("v1", "v2")

# Entries of an engine v2 marker, and entries at file level that are not markers
MARKER_KEYS = ("engine", "enabled", "motif", "seq1", "seq2", "reference", "reference_seq", "repeat_region",
               "samples", "fastq_files", "group_map", "group_mapping", "settings")
V2_ONLY_KEYS = ("samples", "reference", "reference_seq", "repeat_region")
FILE_KEYS = ("schema_version", "settings")
V1_FILE_KEYS = ("filters", "genotype", "summary", "match_threshold")
V1_UNREAD_KEYS = ("min_similarity", "anchor_units", "max_subs")     # common in engine v1 files, but no engine reads them
V1_MARKER_KEYS = V1_FILE_KEYS + V1_UNREAD_KEYS + ("fastq_glob",)
_COMPLETE = {"seq1", "seq2", "motif"}                                # every marker of either engine has these entries
REFERENCE_LETTERS = "ACGTNRYSWKMBDHV"                               # a reference can have unknown bases, a primer cannot
FREE_TEXT = ("source", "note", "notes", "comment")                  # and every name that starts with "_"

# Names that people may write instead of the right one, where comparing the letters would suggest something else
OTHER_NAMES = {"region": "repeat_region", "repeat": "repeat_region", "reference_region": "repeat_region",
               "reference_file": "reference", "fasta": "reference", "unit": "motif", "repeat_unit": "motif",
               "primer1": "seq1", "primer2": "seq2", "forward_primer": "seq1", "reverse_primer": "seq2",
               "fastq": "samples", "files": "samples", "reads": "samples",
               "quality": "min_read_q", "min_quality": "min_read_q"}

FASTQ_ENDINGS = (".fastq", ".fq", ".fastq.gz", ".fq.gz")
MIN_ANCHOR, MAX_ANCHOR = 15, 40
MIN_MOTIF, MAX_MOTIF = 2, 6


def default_max_edits(anchor_len: int) -> int:
    """Differences allowed in an anchor of this length when "max_edits" is not set: 12%."""
    return round(0.12 * anchor_len)


def highest_max_edits(anchor_len: int) -> int:
    """With more differences than this, almost any sequence would be taken for the anchor."""
    return anchor_len // 3


class ConfigError(ValueError):
    """Something in the config file or on the command line must be corrected. The message says what."""


@dataclass(frozen=True)
class V2Settings:
    """Engine v2 settings after "auto" has been replaced. max_tract_bp stays None when it depends on the reference."""
    anchor_len: int = 25
    max_edits: int = 3
    min_read_q: float = 0.0
    max_tract_bp: Optional[int] = None
    min_depth: int = 50
    min_reads: int = 5


SETTING_NAMES = tuple(f.name for f in fields(V2Settings))


@dataclass
class V2Marker:
    """One engine v2 marker, checked and ready to run."""
    marker: str
    motif: str
    seq1: str
    seq2: str
    reference_seq: str                              # upper case, as given (not yet turned to the seq1 direction)
    reference_name: str
    repeat_region: Optional[Tuple[int, int]]        # 1-based inclusive, in the reference as given
    samples: "OrderedDict[str, List[str]]"          # label -> files; empty when fastq_files + group_map are used
    fastq_files: List[str]
    group_map: Dict[str, str]
    settings: V2Settings
    setting_sources: Dict[str, str]                 # name -> "default" | "file" | "marker" | "command line"


# ──────────────────────────────────────────────────────────────────────────────
# Reading the file
# ──────────────────────────────────────────────────────────────────────────────
def load_config(path, labels: bool = False) -> Optional[dict]:
    """
    Read a config file. In a file that uses engine v2, a name that appears twice is an error.

    labels  True for a --group-map file: any name can be a sample ID, and a file that holds only null gives None.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise ConfigError(f"Config file could not be read: {path} ({e.strerror})") from e
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    if not text.strip():
        raise ConfigError(f"{path} is empty.")

    repeated: list = []                             # (block, names that appear more than once in it)
    uses_v2 = []

    def block(pairs):
        d = dict(pairs)
        if len(d) < len(pairs):
            names = [k for k, _ in pairs]
            repeated.append((d, sorted({n for n in names if names.count(n) > 1}, key=names.index)))
        if d.get("engine") == "v2":
            uses_v2.append(True)
        return d

    try:
        data = json.loads(text, object_pairs_hook=block)
    except json.JSONDecodeError as e:
        try:                                        # more forgiving reader, used only if it is installed
            import json5
            repeated.clear()
            uses_v2.clear()
            data = json5.loads(text, object_pairs_hook=block)
            if uses_v2 and "escape" in e.msg:       # it would drop the backslashes of a Windows path without a word
                raise ValueError
        except Exception:
            raise ConfigError(_json_message(path, text, e)) from e
    if data is None and labels:
        return None
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the file must hold one block that starts with {{ and ends with }}.")
    if labels:
        return data
    if "markers" in data and not isinstance(data["markers"], dict):
        if not (is_single_marker(data) or any(isinstance(v, dict) and _COMPLETE <= set(v) for v in data.values())):
            raise ConfigError(f'{path}: "markers" must be a block of the form {{"BAT25": {{...}}, ...}}.')
        print('ℹ️  Not used: "markers", because it is not a block. The markers beside it are used.')
        data = {k: v for k, v in data.items() if k != "markers"}

    if uses_v2 or (_schema_version(data) or 1) >= 2:
        _refuse_repeated_names(path, data, repeated)
    return data


def _json_message(path: Path, text: str, e: json.JSONDecodeError) -> str:
    if text.lstrip().startswith("{\\rtf") or text.startswith("PK\x03\x04"):
        return (f"{path} is a word processor document, not a plain text file. Open it and save the file as plain text "
                "(in TextEdit: Format > Make Plain Text), with a name that ends in .json.")
    lines = text.split("\n")
    shown = lines[e.lineno - 1].strip() if 0 < e.lineno <= len(lines) else ""
    return (f"{path} cannot be read because of a typing mistake at or just before line {e.lineno} ({e.msg}).\n"
            + (f"  Line {e.lineno}: {shown[:120]}\n" if shown else "")
            + "  Usual causes:\n"
              "  - a missing comma between two entries, or an extra comma after the last entry\n"
              '  - a missing quote or bracket, or curly quotes instead of straight ones (")\n'
              "  - a sequence that was pasted over several lines: a sequence must be on one line\n"
              "  - a Windows path with \\: write Windows paths with / instead of \\, for example C:/data/normal.fastq")


def _refuse_repeated_names(path: Path, data: dict, repeated: list) -> None:
    markers, file_cfg = split_config(data)
    problems = []

    def look(block, where):
        for d, names in repeated:
            if d is block:
                problems.extend(where.format(n) for n in names)

    look(data, 'The entry "{}" appears more than once in the file.')
    look(file_cfg.get("settings"), 'The setting "{}" appears more than once in the file-level "settings".')
    if "markers" in data:
        look(data["markers"], 'The marker name "{}" appears more than once. Give every marker its own name.')
    for name, cfg in markers.items():
        if isinstance(cfg, dict) and cfg.get("engine") == "v2":
            look(cfg, f'Marker "{name}": the entry "{{}}" appears more than once.')
            for key in ("settings", "samples", "group_map", "group_mapping"):
                look(cfg.get(key), f'Marker "{name}": the name "{{}}" appears more than once in "{key}".')
    spellings: Dict[str, List[str]] = {}
    for name, cfg in markers.items():
        if isinstance(cfg, dict) and not name.startswith("_"):
            spellings.setdefault(name.casefold(), []).append(f'"{name}"')
    problems += [f'The marker names {" and ".join(names)} differ only in capitals, so one could replace the results of the '
                 "other. Give every marker its own name." for names in spellings.values() if len(names) > 1]
    if problems:
        raise ConfigError(f"{path}: every name can be used only once.\n" + "\n".join(f"  - {p}" for p in problems))


def split_config(data: Mapping[str, Any]) -> Tuple[dict, dict]:
    """
    Split a config into (markers, file-level entries). Two layouts are accepted:
      {"markers": {"BAT25": {...}}, "settings": {...}}     and     {"BAT25": {...}, "D2S123": {...}}
    In the second layout only "schema_version" and "settings" count as file-level entries, unless they hold a marker.
    """
    _check_layout(data)
    if "markers" in data:
        return dict(data["markers"]), {k: v for k, v in data.items() if k != "markers"}
    markers = {k: v for k, v in data.items() if isinstance(v, dict)
               and (k not in FILE_KEYS + V1_FILE_KEYS or _COMPLETE <= set(v))}
    return markers, {k: data[k] for k in FILE_KEYS if k in data and k not in markers}


def _check_layout(data: Mapping[str, Any]) -> None:
    """Stop when the only markers in the file are one level too deep. A file with a marker in the right place passes."""
    def like_marker(block):
        return isinstance(block, dict) and bool(_COMPLETE & set(block))

    def holds_markers(block):
        return isinstance(block, dict) and any(like_marker(v) for v in block.values())

    inner = data.get("markers")
    if is_single_marker(data) or any(like_marker(v) for v in data.values()) or holds_markers(inner):
        return
    for place in (data, inner) if isinstance(inner, dict) else (data,):
        for name, block in place.items():
            if isinstance(block, dict) and holds_markers(block.get("markers")):
                raise ConfigError(f'The block "markers" is inside a block called "{name}". It must stand at the top of the file.')
    if isinstance(inner, dict):
        names = [name for name, block in inner.items() if holds_markers(block)]
        if names:
            raise ConfigError(f'The markers are one level too deep, inside "{names[0]}". They must stand directly in the '
                              'block "markers".')
        return
    names = [name for name, block in data.items() if holds_markers(block)]
    if len(names) == 1:
        raise ConfigError(f'The markers are inside a block called "{names[0]}". This block must be called "markers".')
    if names:
        raise ConfigError(f'The markers are inside several blocks ({", ".join(names)}). They must all stand in one block '
                          'called "markers".')


def is_single_marker(data: Mapping[str, Any]) -> bool:
    """True when the file holds the entries of one marker directly: {"seq1": "...", "seq2": "...", ...}."""
    return any(isinstance(data.get(k), str) for k in ("seq1", "seq2", "motif"))


def select_marker(data: Mapping[str, Any], marker: str) -> Tuple[dict, dict]:
    """Return (entries of `marker`, file-level entries)."""
    markers, file_cfg = split_config(data)
    if "markers" in data and marker not in markers and isinstance(data.get(marker), dict):
        return data[marker], file_cfg               # accepted by earlier versions
    if marker in markers:
        cfg = markers[marker]
        if not isinstance(cfg, dict):
            raise ConfigError(f'Marker "{marker}" must be a block of the form {{"seq1": "...", ...}}.')
        return cfg, file_cfg
    if is_single_marker(data):
        return ({k: v for k, v in data.items() if k != "schema_version"},
                {k: v for k, v in data.items() if k == "schema_version"})
    names = [str(m) for m in markers]
    close = difflib.get_close_matches(marker, names, 1, 0.6)
    raise ConfigError(f'Marker "{marker}" is not in the config file.'
                      + (f' Did you mean "{close[0]}"?' if close else "")
                      + (f' Markers in the file: {", ".join(names)}.' if names else " The file has no markers."))


# ──────────────────────────────────────────────────────────────────────────────
# Which engine, and is the marker switched on
# ──────────────────────────────────────────────────────────────────────────────
def marker_engine(cfg: Mapping[str, Any]) -> str:
    """"v1" or "v2". Without an "engine" entry it is "v1", whatever the motif."""
    if "engine" not in cfg:
        return "v1"
    if cfg["engine"] not in ENGINES:
        raise ConfigError(f'"engine" is {json.dumps(cfg["engine"], default=str)}, but it must be "v1" (the original '
                          'MSI engine) or "v2" (EMAST and other repeats).')
    return cfg["engine"]


def _schema_version(file_cfg: Optional[Mapping[str, Any]]) -> Optional[int]:
    """The "schema_version" of a file: 1 when there is none, None when it is not a whole number. "2" and 2.0 are 2."""
    value = (file_cfg or {}).get("schema_version", 1)
    try:
        number = float(value)
        return int(number) if number.is_integer() and not isinstance(value, bool) else None
    except (TypeError, ValueError, OverflowError):
        return None


def is_enabled(marker_cfg: Mapping[str, Any], file_cfg: Optional[Mapping[str, Any]] = None) -> bool:
    """
    False when the marker has "enabled": false. The entry is only looked at when the marker names an engine or
    the file has "schema_version" 2 or higher, so older files run as before.
    """
    if "enabled" not in marker_cfg or not ("engine" in marker_cfg or (_schema_version(file_cfg) or 1) >= 2):
        return True
    value = marker_cfg["enabled"]
    if not isinstance(value, bool):
        raise ConfigError(f'"enabled" is {json.dumps(value, default=str)}, but it must be true or false '
                          "(without quotes).")
    return value


def uses_engine_v2(data: Mapping[str, Any]) -> bool:
    """True when the file has an engine v2 marker that is not switched off. A wrong engine name counts as well."""
    return any(isinstance(cfg, dict) and cfg.get("engine", "v1") != "v1" and cfg.get("enabled") is not False
               and not str(name).startswith("_") for name, cfg in split_config(data)[0].items())


def is_note(name: str, entry: Any, data: Mapping[str, Any]) -> bool:
    """
    True for an entry of "markers" whose name starts with "_": a remark, or a marker that was put aside. Only in an
    older file, a complete engine v1 marker with such a name still runs as before.
    """
    if not str(name).startswith("_"):
        return False
    older = not uses_engine_v2(data) and (_schema_version(data) or 1) < 2
    return not (older and isinstance(entry, dict) and "engine" not in entry and {"seq1", "seq2", "motif"} <= set(entry))


def check_file_entries(data: Mapping[str, Any]) -> None:
    """
    In a file with an engine v2 marker, stop when an entry at the top of the file would be ignored or when
    "schema_version" cannot be read. Files without engine v2 markers run as before.
    """
    if not uses_engine_v2(data) or (is_single_marker(data) and "markers" not in data):
        return
    if "markers" in data:
        names = [k for k in data if k != "markers"]
    else:                                           # blocks are markers here, unless nothing in them belongs to a marker
        names = [k for k, v in data.items() if not isinstance(v, dict) or (v and not set(MARKER_KEYS) & set(v))]
    problems = _unknown_entries(names, FILE_KEYS, FILE_KEYS + V1_FILE_KEYS + V1_UNREAD_KEYS)
    if _schema_version(data) is None:
        problems.append(f'"schema_version" is {json.dumps(data["schema_version"], default=str)}, but it must be a whole '
                        "number (2 for this version).")
    if problems:
        raise ConfigError("The entries at the top of the config file (outside the markers) need "
                          f"{len(problems)} correction{'s' if len(problems) > 1 else ''}:\n"
                          + "\n".join(f"  - {p}" for p in problems))


def missing_engine(cfg: Mapping[str, Any]) -> List[str]:
    """Entries that only engine v2 reads, in a marker that names no engine. Empty when there is nothing to say."""
    return [] if "engine" in cfg else [k for k in V2_ONLY_KEYS if cfg.get(k)]


# ──────────────────────────────────────────────────────────────────────────────
# Engine v2 settings
# ──────────────────────────────────────────────────────────────────────────────
#            name            type   lowest      highest     wording
_LIMITS = {
    "anchor_len":   (int,   MIN_ANCHOR, MAX_ANCHOR, f"a whole number from {MIN_ANCHOR} to {MAX_ANCHOR}"),
    "max_edits":    (int,   0, None, "a whole number, 0 or more"),
    "min_read_q":   (float, 0, None, "a number, 0 or more (0 = off)"),
    "max_tract_bp": (int,   1, None, "a whole number, 1 or more"),
    "min_depth":    (int,   0, None, "a whole number, 0 or more"),
    "min_reads":    (int,   0, None, "a whole number, 0 or more"),
}


def _setting_value(name: str, raw: Any):
    """Checked value of one setting; None means "auto" (the default). Text such as "30" is accepted."""
    kind, low, high, wording = _LIMITS[name]
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == "auto"):
        return None
    try:
        if isinstance(raw, bool):
            raise ValueError
        value = float(raw)
        if not math.isfinite(value) or (kind is int and value != int(value)):
            raise ValueError
        value = kind(value)
        if value < low or (high is not None and value > high):
            raise ValueError
    except (TypeError, ValueError):
        raise ConfigError(f'"{name}" is {json.dumps(raw, default=str)}, but it must be {wording}, '
                          'or "auto" for the default.') from None
    return value


def _setting_problems(settings: Any, where: str) -> List[str]:
    """Problems in one group of settings: unknown names and values that cannot be used."""
    if not isinstance(settings, Mapping):
        return [f'{where}: "settings" must be a block of the form {{"min_depth": 50}}.']
    problems = []
    for name, raw in settings.items():
        if str(name).startswith("_"):               # notes such as "_comment"
            continue
        if name not in SETTING_NAMES:
            close = difflib.get_close_matches(str(name).lower(), SETTING_NAMES, 1, 0.5)
            problems.append(f'{where}: there is no setting called "{name}". '
                            + (f'Did you mean "{close[0]}"?' if close
                               else f'The settings are: {", ".join(SETTING_NAMES)}.'))
            continue
        try:
            _setting_value(name, raw)
        except ConfigError as e:
            problems.append(f"{where}: {e}")
    return problems


def parse_overrides(items) -> Dict[str, str]:
    """Turn the command-line form ["anchor_len=30", ...] into {"anchor_len": "30", ...} and check it."""
    found: Dict[str, str] = {}
    problems = []
    for item in items or []:
        name, sign, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not sign or not name or not value:
            problems.append(f'--set {item}: write it as name=value, for example --set anchor_len=30.')
        elif name in found:
            problems.append(f'--set {name} is given more than once.')
        else:
            found[name] = value
    problems += _setting_problems(found, "--set")
    if problems:
        raise ConfigError("\n".join(problems))
    return found


def _resolve_settings(marker_settings, file_settings, overrides, problems: List[str]):
    layers = [("command line", "--set", overrides), ("marker", "Marker settings", marker_settings),
              ("file", "File-level settings", file_settings)]
    usable = []
    for source, where, settings in layers:
        settings = {} if settings is None else settings
        found = _setting_problems(settings, where)
        problems.extend(found)
        if not found:
            usable.append((source, settings))

    values, sources = {}, {}
    for name in SETTING_NAMES:
        values[name], sources[name] = None, "default"
        for source, settings in usable:
            if name in settings:
                values[name] = _setting_value(name, settings[name])
                sources[name] = "default" if values[name] is None else source
                break
    defaults = V2Settings()
    for name in ("anchor_len", "min_read_q", "min_depth", "min_reads"):
        if values[name] is None:
            values[name] = getattr(defaults, name)
    if values["max_edits"] is None:
        values["max_edits"] = default_max_edits(values["anchor_len"])
    elif values["max_edits"] > highest_max_edits(values["anchor_len"]):
        problems.append(f'"max_edits" is {values["max_edits"]}. With "anchor_len" {values["anchor_len"]} it can be at most '
                        f'{highest_max_edits(values["anchor_len"])}, and less for some markers; with more, almost any '
                        'sequence would be accepted.')
    return V2Settings(**values), sources


# ──────────────────────────────────────────────────────────────────────────────
# Engine v2 markers
# ──────────────────────────────────────────────────────────────────────────────
def unused_entries(marker_cfg: Mapping[str, Any]) -> List[str]:
    """Engine v1 entries that engine v2 does not read. Used for a notice."""
    return [k for k in marker_cfg if k in V1_MARKER_KEYS]


def _unknown_entries(names, usual, accepted) -> List[str]:
    """One line for every name that nothing reads, with the name that was probably meant."""
    problems = []
    for name in map(str, names):
        if name in accepted or name in FREE_TEXT or name.startswith("_"):
            continue
        if name in SETTING_NAMES:
            problems.append(f'"{name}" belongs inside "settings": {{"{name}": ...}}.')
            continue
        if name in MARKER_KEYS:                     # only possible at the top of the file
            problems.append(f'"{name}" belongs inside a marker.')
            continue
        close = OTHER_NAMES.get(name.lower())
        if close not in usual + SETTING_NAMES:
            close = next(iter(difflib.get_close_matches(name.lower(), usual + SETTING_NAMES, 1, 0.65)), None)
        problems.append(f'There is no entry called "{name}". ' + (
            f'Did you mean "{close}"?' + (' It belongs inside "settings".' if close in SETTING_NAMES else "") if close
            else f'The entries are: {", ".join(usual)}. Write your own remarks under "note".'))
    return problems


def _dna(value: Any, what: str, problems: List[str], letters: str = "ACGT") -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        problems.append(f"{what} is blank. Fill it in.")
        return ""
    if not isinstance(value, str):
        problems.append(f"{what} must be text in quotes.")
        return ""
    seq = re.sub(r"\s+", "", value).upper()
    wrong = sorted(set(seq) - set(letters))
    if wrong:
        hint = (" Leave out the title, which starts with >, and write only the bases." if ">" in wrong
                else " Write only the bases, without 5' and 3'." if re.search("[53]['\u2019\u2032]", value)
                else " Remove the numbers." if re.search("[0-9]", seq) else "")
        problems.append(f"{what} contains {' '.join(wrong)}. Only the letters A, C, G and T can be used"
                        + (" (and N or other standard letters for unknown bases)." if len(letters) > 4 else ".") + hint)
        return ""
    return seq


def _smallest_unit(motif: str) -> str:
    return next(motif[:n] for n in range(1, len(motif) + 1)
                if len(motif) % n == 0 and motif[:n] * (len(motif) // n) == motif)


def _read_motif(value: Any, problems: List[str]) -> str:
    written = re.sub(r"\s+", "", value).upper() if isinstance(value, str) else ""
    whole_repeat = re.fullmatch(r"[(\[{]?([ACGT]+)[)\]}]?(N|[X*]?[0-9]+([-\u2013][0-9]+)?)?", written)
    if whole_repeat and whole_repeat[1] != written:                             # (AAAG)n, [AAAG]12, AAAGn
        problems.append(f'The repeat unit "motif" is "{value.strip()}". Write only the unit: '
                        f'"motif": "{_smallest_unit(whole_repeat[1])}".')
        return ""
    motif = _dna(value, 'The repeat unit "motif"', problems)
    _check_motif(motif, problems)
    return motif


def _check_motif(motif: str, problems: List[str]) -> None:
    if not motif:
        return
    unit = _smallest_unit(motif)
    if len(unit) < MIN_MOTIF:
        problems.append(f'The motif "{motif}" is a run of one base. Engine v2 measures repeats with a unit of '
                        f'{MIN_MOTIF} to {MAX_MOTIF} bases. For MSI markers such as BAT25 use engine v1: '
                        'write "engine": "v1".')
    elif unit != motif:
        problems.append(f'The motif "{motif}" is "{unit}" written {len(motif) // len(unit)} times. '
                        f'Write one unit: "motif": "{unit}".')
    elif len(motif) > MAX_MOTIF:
        problems.append(f'The motif "{motif}" has {len(motif)} bases. Engine v2 measures repeats with a unit of '
                        f'{MIN_MOTIF} to {MAX_MOTIF} bases.')


def _find_file(name: str, config_dir, folder: bool = False) -> Tuple[Optional[str], str]:
    """
    Look next to the config file first, then in the current folder. With `folder`, a folder is accepted as well.
    Returns (path or None, places looked in).
    """
    path = Path(os.path.expanduser(name))
    places = [Path()] if path.is_absolute() else ([Path(config_dir)] if config_dir is not None else []) + [Path(".")]
    for place in places:
        try:
            if (place / path).is_file() or (folder and (place / path).is_dir()):
                return str(place / path), ""
        except (OSError, ValueError):               # no file can have this name, for example because it is too long
            pass
    if path.is_absolute():
        return None, str(path.parent)
    return None, " and ".join(dict.fromkeys(str(p.resolve()) for p in places))


def shown_path(name: str) -> str:
    """The path as it was typed: "C:\\new" with one backslash is read from a JSON file as C:, a line break and "ew"."""
    return str(name).translate({8: "\\b", 9: "\\t", 10: "\\n", 12: "\\f", 13: "\\r"})


def path_hint(name: str) -> str:
    """What to do about a path that was changed by backslashes; empty for other paths."""
    if shown_path(name) == str(name):
        return ""
    return " Write Windows paths with / instead of \\, for example C:/data/normal.fastq."


def _without_spaces(text: str) -> str:
    """The text in upper case without white space and without a title line that starts with ">"."""
    lines = text.strip().splitlines()
    return re.sub(r"\s+", "", "".join(lines[lines[0].startswith(">"):])).upper() if lines else ""


def _share_of_bases(text: str) -> float:
    return sum(c in "ACGTN" for c in text) / len(text) if text else 0.0


def _is_sequence(text: str) -> bool:
    text = _without_spaces(text)
    return len(text) >= 30 and (not set(text) - set(REFERENCE_LETTERS) or _share_of_bases(text) > 0.9)


def _is_file_name(text: str) -> bool:
    text = text.strip()
    if text.startswith(">"):
        return False
    if re.search(r"\.(fa|fasta|fas|fna|seq|txt)(\.gz)?$", text, re.IGNORECASE):
        return True
    return bool(re.search(r"[/\\]|^[A-Za-z]:", text)) and _share_of_bases(_without_spaces(text)) < 0.8


def _without_title(value: Any, problems: List[str], notices: List[str]) -> Any:
    """Leave out the title line of a pasted FASTA sequence."""
    lines = value.strip().splitlines() if isinstance(value, str) else []
    if len(lines) < 2 or not lines[0].startswith(">"):
        return value
    rest = "\n".join(lines[1:])
    if ">" in rest:
        problems.append('"reference_seq" has more than one sequence. Keep only the one that contains both primers.')
    else:
        notices.append(f'the title line of "reference_seq" was left out ({lines[0].strip()[:60]}).')
    return rest


def _read_reference(cfg: Mapping[str, Any], config_dir, problems: List[str], notices: List[str]) -> Tuple[str, str]:
    """Reference sequence (upper case) and its name, from "reference" (a FASTA file) or "reference_seq"."""
    has_file, has_seq = (cfg.get(k) not in (None, "") for k in ("reference", "reference_seq"))
    if has_file == has_seq:
        problems.append('Give "reference" (a FASTA file) or "reference_seq" (the sequence itself), not both.' if has_file
                        else 'There is no reference. Add "reference" (a FASTA file with one sequence that contains both '
                             'primers) or "reference_seq" (the sequence itself).')
        return "", ""
    if has_seq:
        given = str(cfg["reference_seq"]).strip()
        if _is_file_name(given):
            problems.append(f'"reference_seq" holds a file name ({shown_path(given)[:80]}). Write a file name under '
                            '"reference".')
            return "", ""
        found: List[str] = []
        value = _without_title(cfg["reference_seq"], found, notices)
        problems += found
        return "" if found else _dna(value, '"reference_seq"', problems, REFERENCE_LETTERS), "reference_seq"

    name = cfg["reference"]
    if not isinstance(name, str):
        problems.append('"reference" must be the name of one FASTA file, in quotes.')
        return "", ""
    path, looked = _find_file(name, config_dir)
    if path is None and _is_sequence(name):
        problems.append('"reference" holds a sequence. Write a sequence under "reference_seq".')
        return "", ""
    if path is None:
        problems.append(f"Reference file not found: {shown_path(name)} (looked in {shown_path(looked)})."
                        + path_hint(name))
        return "", ""
    title, parts = None, []
    try:
        with open(path, encoding="utf-8-sig") as handle:
            for line in handle:
                line = line.strip()
                if line.startswith(">"):
                    if title is not None:
                        problems.append(f"The reference file {name} has more than one sequence. Keep only the one that "
                                        "contains both primers.")
                        return "", ""
                    title = line[1:].strip()
                elif line and title is None:
                    problems.append(f'The reference file {name} is not a FASTA file: its first line must start with ">".')
                    return "", ""
                else:
                    parts.append(line)
    except (OSError, UnicodeDecodeError):
        problems.append(f"The reference file {name} could not be read. It must be a plain FASTA text file "
                        "(unzip it first if it ends in .gz).")
        return "", ""
    if not "".join(parts):
        problems.append(f"The reference file {name} has no sequence.")
        return "", ""
    return (_dna("".join(parts), f"The reference file {name}", problems, REFERENCE_LETTERS),
            title.split()[0] if title else Path(path).name)


def _region(value: Any, length: int, problems: List[str]) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    whole = isinstance(value, (list, tuple)) and len(value) == 2 and all(
        isinstance(v, int) and not isinstance(v, bool) for v in value)
    if not whole or not 1 <= value[0] <= value[1]:
        problems.append('"repeat_region" must be [start, end]: two whole numbers, the first and last base of the repeat '
                        "in the reference, counted from 1.")
        return None
    if length and value[1] > length:
        problems.append(f'"repeat_region" ends at base {value[1]}, but the reference has only {length} bases.')
        return None
    return int(value[0]), int(value[1])


def fastq_files_in(folder) -> List[str]:
    """The FASTQ files directly in a folder, sorted by name. Hidden files are left out."""
    return sorted(str(f) for f in Path(folder).iterdir()
                  if f.is_file() and f.name.lower().endswith(FASTQ_ENDINGS) and not f.name.startswith("."))


def _fastq_paths(files: Any, what: str, config_dir, must_exist: bool, problems: List[str], notices: List[str]) -> List[str]:
    """
    Check a FASTQ file name, a folder with FASTQ files, or a list of them. Files that are not found keep the name that
    was given.
    """
    if isinstance(files, (str, os.PathLike)):
        files = [files]
    if not isinstance(files, (list, tuple)) or not files or not all(
            isinstance(f, (str, os.PathLike)) and str(f).strip() for f in files):
        problems.append(f"{what} must be a FASTQ file name, a folder name, or a list of them.")
        return []
    found = []
    for name in map(str, files):
        if "*" in name:
            problems.append(f'{what}: {shown_path(name)} cannot be used, because of the "*". Write the folder name instead: '
                            f'"{shown_path(os.path.dirname(name[:name.index("*")])) or "."}". All FASTQ files in the '
                            "folder are then used.")
            continue
        path, looked = _find_file(name, config_dir, folder=True)
        if path is not None and os.path.isdir(path):
            inside = fastq_files_in(path)
            if inside:
                notices.append(f"{what}: {len(inside)} FASTQ file{'s' if len(inside) > 1 else ''} in the folder {name}.")
            else:
                problems.append(f"{what}: the folder {name} has no FASTQ files (their names must end in "
                                f"{', '.join(FASTQ_ENDINGS)}). Folders inside it are not searched.")
            found += inside
            continue
        if not name.lower().endswith(FASTQ_ENDINGS):
            problems.append(f"{what}: {shown_path(name)} is not a FASTQ file (the name must end in "
                            f"{', '.join(FASTQ_ENDINGS)})" + ("." if path else ", and there is no folder with this name "
                                                              f"(looked in {shown_path(looked)}).") + path_hint(name))
            continue
        if path is None and must_exist:
            problems.append(f"{what}: file not found: {shown_path(name)} (looked in {shown_path(looked)})." + path_hint(name))
        found.append(path or name)
    return found


def _read_samples(cfg: Mapping[str, Any], config_dir, require: bool, problems: List[str], notices: List[str]):
    """Returns (samples, fastq_files, group_map); one of the two ways of naming samples is filled."""
    samples: "OrderedDict[str, List[str]]" = OrderedDict()
    files: List[str] = []
    group_map: Dict[str, str] = {}
    given_map = cfg.get("group_map") or cfg.get("group_mapping")
    old_way = bool(cfg.get("fastq_files") or given_map)

    if cfg.get("samples") and old_way:
        problems.append('Name the samples in one way only: either "samples", or "fastq_files" with "group_map".')
    elif cfg.get("samples"):
        if not isinstance(cfg["samples"], Mapping):
            problems.append('"samples" must be a block of the form {"Normal": "normal.fastq", "Tumor": "tumor.fastq"}.')
        else:
            for label, names in cfg["samples"].items():
                label = str(label).strip()
                if not label:
                    problems.append('A sample in "samples" has no name.')
                    continue
                if label in samples:
                    problems.append(f'Two samples have the name "{label}" (a space before or after a name does not count). '
                                    "Give every sample its own name.")
                    continue
                samples[label] = _fastq_paths(names, f'Sample "{label}"', config_dir, require, problems, notices)
    elif old_way:
        if not cfg.get("fastq_files"):
            problems.append('"group_map" is given, but "fastq_files" is missing. Add the FASTQ files.')
        else:
            files = _fastq_paths(cfg["fastq_files"], '"fastq_files"', config_dir, require, problems, notices)
        if not given_map:
            problems.append('"fastq_files" is given, but "group_map" is missing. Add it, or list the files under "samples" '
                            'instead: {"Normal": "normal.fastq", "Tumor": "tumor.fastq"}.')
        elif not isinstance(given_map, Mapping):
            problems.append('"group_map" must be a block of the form {"ID in the read names": "sample label"}.')
        else:
            group_map = {str(k): str(v).strip() for k, v in given_map.items()}
            for label in sorted({v for v in group_map.values() if list(group_map.values()).count(v) > 1}):
                problems.append(f'"group_map" gives the label "{label}" to more than one ID. Give every ID its own label.')
    elif require:
        problems.append('There are no samples. Add "samples": {"Normal": "normal.fastq", "Tumor": "tumor.fastq"}.')

    seen: Dict[str, str] = {}
    for name in [f for group in samples.values() for f in group] + files:
        real = os.path.realpath(name)
        if real in seen:
            problems.append(f"The file {name} is listed more than once, so its reads would be counted twice.")
        seen[real] = name
    return samples, files, group_map


def resolve_v2(marker: str, marker_cfg: Mapping[str, Any], file_cfg: Optional[Mapping[str, Any]] = None,
               overrides: Optional[Mapping[str, Any]] = None, config_dir=None, require_samples: bool = True) -> V2Marker:
    """
    Check the entries of one engine v2 marker and fill in the defaults. All problems are reported together. What was
    done to the input (a title line left out, files taken from a folder) is printed.

    overrides       settings from the command line; they win over the marker's and the file's settings
    config_dir      folder of the config file; files are looked for there first, then in the current folder
    require_samples False: samples may be missing, and sample files need not exist (used by "msianalyzer check")
    """
    problems = _unknown_entries(marker_cfg, tuple(k for k in MARKER_KEYS if k != "group_mapping"),
                                MARKER_KEYS + V1_MARKER_KEYS)
    notices: List[str] = []
    wrong = sorted(set('/\\:*?"<>|') & set(marker))
    if wrong or not marker.strip():
        problems.append("The marker name is used for file names and " + (
            f"cannot contain {' '.join(wrong)}" if wrong else "cannot be blank") + ".")

    motif = _read_motif(marker_cfg.get("motif"), problems)
    seq1 = _dna(marker_cfg.get("seq1"), 'The first primer "seq1"', problems)
    seq2 = _dna(marker_cfg.get("seq2"), 'The second primer "seq2"', problems)
    reference_seq, reference_name = _read_reference(marker_cfg, config_dir, problems, notices)
    region = _region(marker_cfg.get("repeat_region"), len(reference_seq), problems)
    samples, files, group_map = _read_samples(marker_cfg, config_dir, require_samples, problems, notices)
    settings, sources = _resolve_settings(marker_cfg.get("settings"), (file_cfg or {}).get("settings"),
                                          overrides or {}, problems)
    if problems:
        raise ConfigError(f'Marker "{marker}" needs {len(problems)} correction{"s" if len(problems) > 1 else ""}:\n'
                          + "\n".join(f"  - {p}" for p in problems))
    for text in notices:
        print(f"ℹ️  {marker}: {text}")
    return V2Marker(marker=marker, motif=motif, seq1=seq1, seq2=seq2, reference_seq=reference_seq,
                    reference_name=reference_name, repeat_region=region, samples=samples, fastq_files=files,
                    group_map=group_map, settings=settings, setting_sources=sources)
