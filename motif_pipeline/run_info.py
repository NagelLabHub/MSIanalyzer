"""
run_parameters.json: a record of how an engine v2 run was made, so that it can be repeated.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from .config import V2Marker


def write_run_parameters(out_dir, m: V2Marker, design=None, *, command: Optional[str] = None) -> str:
    """
    Write run_parameters.json into `out_dir` and return its path.

    m        the checked marker (see config.resolve_v2)
    design   the LocusDesign made from it; adds the repeat, the anchors and the limits that were worked out
    command  the command line; leave it out when the run was started from Python
    """
    from . import __version__

    if m.samples:
        inputs = [(label, f) for label, files in m.samples.items() for f in files]
    else:
        inputs = [(None, f) for f in m.fastq_files]
    record = {
        "engine": "v2",
        "msianalyzer_version": __version__,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": command or "started from Python",
        "marker": m.marker,
        "motif": m.motif,
        "seq1": m.seq1,
        "seq2": m.seq2,
        "settings": {name: {"value": "auto" if value is None else value, "source": m.setting_sources[name]}
                     for name, value in asdict(m.settings).items()},
        "reference": {
            "name": m.reference_name,
            "length_bp": len(m.reference_seq),
            "sha256": hashlib.sha256(m.reference_seq.encode()).hexdigest(),
            "sha256_note": "checksum of the sequence in capital letters, without line breaks",
            "repeat_region_from_config": list(m.repeat_region) if m.repeat_region else None,
        },
        "input_files": [{"sample": label, "file": str(f), "bytes": os.path.getsize(f) if os.path.isfile(f) else None}
                        for label, f in inputs],
        "group_map": m.group_map or None,
    }
    if design is not None:
        record["repeat"] = {
            "motif_from_seq1_to_seq2": design.motif_used,
            "first_base_in_amplicon": design.tract_start + 1,
            "last_base_in_amplicon": design.tract_end,
            "repeat_region_in_reference": list(design.ref_region),
            "reference_length_bp": design.ref_tract_bp,
            "reference_structure": design.ref_structure,
        }
        record["anchors"] = {
            "left": design.left_anchor,
            "right": design.right_anchor,
            "max_edits_left": design.max_edits_left,
            "max_edits_right": design.max_edits_right,
        }
        record["max_tract_bp_used"] = design.max_tract_bp
        record["warnings"] = list(design.warnings)

    path = Path(out_dir) / "run_parameters.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return str(path)
