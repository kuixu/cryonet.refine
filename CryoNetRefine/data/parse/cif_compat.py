"""Handle a narrowly defined redundant mmCIF chain table."""

from pathlib import Path

import gemmi


def remove_redundant_struct_asym(path: Path, destination: Path) -> Path:
    if path.suffix.lower() not in (".cif", ".mmcif"):
        return path
    try:
        gemmi.cif.read(str(path))
        return path
    except RuntimeError as exc:
        if "duplicate tag _struct_asym.id" not in str(exc):
            raise

    doc = gemmi.cif.read_string(path.read_bytes(), check_level=0)
    changed = False
    for block in doc:
        loops = [item for item in block if item.loop and
                 "_struct_asym.id" in item.loop.tags]
        if not loops:
            continue
        if len(loops) != 2:
            raise ValueError("Ambiguous duplicate _struct_asym.id tables")
        single = [item for item in loops if list(item.loop.tags) == ["_struct_asym.id"]]
        full = [item for item in loops if "_struct_asym.entity_id" in item.loop.tags]
        if len(single) != 1 or len(full) != 1:
            raise ValueError("Cannot safely reconcile _struct_asym tables")
        ids = list(single[0].loop.values)
        loop = full[0].loop
        col = list(loop.tags).index("_struct_asym.id")
        full_ids = list(loop.values)[col::loop.width()]
        if len(ids) != len(set(ids)) or len(full_ids) != len(set(full_ids)) or set(ids) != set(full_ids):
            raise ValueError("Conflicting _struct_asym.id tables")
        single[0].erase()
        changed = True
    if not changed:
        raise ValueError("No redundant _struct_asym.id table found")
    text = doc.as_string()
    gemmi.cif.read_string(text)
    destination.write_text(text)
    return destination
