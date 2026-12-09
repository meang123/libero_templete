"""Cells of the team's LIBERO-Object template (sheet '템플릿_결과', T107) as lists of operations on the target.

Standard library only, Python 3.8 syntax: imported by the LIBERO client venv (build, runner) and the openpi venv (tests,
summary). Decisions are cited by D-number (research context document); nothing here decides research questions. Combination
cells take their levels from a researcher-set file (Q79); without it they cannot be resolved.
"""

import dataclasses
import json
from typing import Dict, List, Optional, Tuple

OP_ORDER = ("shift", "distractors", "new_type", "design", "hue", "copies", "support", "yaw", "tilt")
SEED_TASK_OFFSET = 3000  # noise-seed task id = 3000 + task index, the same in every cell (paired, research R9)
N_INIT = 50


class ComboLevelsMissing(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class Op:
    kind: str
    arg: object = None


@dataclasses.dataclass(frozen=True)
class Task:
    idx: int
    stem: str
    target_category: str

    @property
    def target_instance(self) -> str:
        return self.target_category + "_1"

    @property
    def prompt(self) -> str:
        """LIBERO's benchmark language (from the file name): what openpi main.py sends and pi05_libero trained on."""
        return self.stem.replace("_", " ")


@dataclasses.dataclass(frozen=True)
class Cell:
    name: str
    team_axis: int  # 0 baseline, 1 pose, 2 appearance, 3 type, 4 count (combos: 0)
    kind: str  # built | external | combo
    ops: Tuple[Op, ...] = ()
    tasks: Tuple[int, ...] = tuple(range(10))
    compare_id: str = ""
    decisions: Tuple[str, ...] = ()
    optional: bool = False
    needs_oracle: bool = False
    source: str = ""  # external: LIBERO-PRO folder name
    axes: Tuple[int, ...] = ()  # combo: team axes


_TARGETS = ("alphabet_soup", "cream_cheese", "salad_dressing", "bbq_sauce", "ketchup", "tomato_sauce", "butter", "milk",
            "chocolate_pudding", "orange_juice")
TASKS = tuple(Task(i, "pick_up_the_{}_and_place_it_in_the_basket".format(c), c) for i, c in enumerate(_TARGETS))
GROCERIES = _TARGETS  # seen objects available for N-dist-more, in this order
NEW_TYPES = ("macaroni_and_cheese", "popcorn")  # in LIBERO assets, in no task file (7.38절)


def new_type_for(task_idx: int) -> str:
    return NEW_TYPES[0] if task_idx < 5 else NEW_TYPES[1]


def seed_task_id(task_idx: int) -> int:
    return SEED_TASK_OFFSET + task_idx


def _built(name, axis, ops, compare="", decisions=("D-153",), tasks=tuple(range(10)), oracle=False):
    return Cell(name, axis, "built", tuple(ops), tuple(tasks), compare, tuple(decisions), needs_oracle=oracle)


_COMBOS = ("12", "13", "14", "23", "24", "34", "123", "124", "134", "234", "1234")

CELLS = (
    _built("E1-0", 0, (), decisions=("D-150", "D-153")),
    Cell("AN-Obj", 2, "external", compare_id="LP-Object-Obj", decisions=("D-154",), source="libero_object_object"),
    Cell("AN-Pos", 1, "external", compare_id="LP-Object-Pos", decisions=("D-152", "D-154"), source="libero_object_swap"),
    _built("P-xy-1", 1, (Op("shift", 1),), "RV-x7", ("D-149", "D-153")),
    _built("P-xy-2", 1, (Op("shift", 2),), "RV-x14", ("D-149", "D-153")),
    _built("P-xy-3", 1, (Op("shift", 3),), "RV-x21", ("D-149", "D-153")),
    _built("P-yaw-45", 1, (Op("yaw", 45),), "VG-SF-TargetObjectOrientation"),
    _built("P-yaw-90", 1, (Op("yaw", 90),)),
    _built("P-yaw-180", 1, (Op("yaw", 180),)),
    _built("P-tilt", 1, (Op("tilt", 90),), oracle=True),
    _built("P-z-low", 1, (Op("support", "plate"),), oracle=True),
    _built("P-z-high", 1, (Op("support", "white_storage_box"),), oracle=True),
    _built("A-color-1", 2, (Op("hue", 90),), "VG-SF-TargetObjectColor", ("D-155", "D-157")),
    _built("A-color-2", 2, (Op("hue", 180),), decisions=("D-155", "D-157")),
    _built("A-design", 2, (Op("design", "new_salad_dressing"),), tasks=(2,)),
    _built("T-new", 3, (Op("new_type", "per_task"),), "LX-L4-UO"),
    _built("N-same-2", 4, (Op("copies", 2),)),
    _built("N-same-3", 4, (Op("copies", 3),)),
    _built("N-dist-less", 4, (Op("distractors", "keep2"),)),
    _built("N-dist-more", 4, (Op("distractors", "add3"),), "VG-SF-ClutterDistractorAddition"),
) + tuple(
    Cell("C-" + a, 0, "combo", compare_id="LX-L4" if a == "1234" else "", decisions=("D-156",),
         axes=tuple(int(c) for c in a)) for a in _COMBOS
) + (
    Cell("AN-x7", 1, "external", compare_id="RV-x7", optional=True, source="libero_object_temp_x0.1"),
    Cell("AN-x14", 1, "external", compare_id="RV-x14", optional=True, source="libero_object_temp_x0.2"),
    Cell("AN-x21", 1, "external", compare_id="RV-x21", optional=True, source="libero_object_temp_x0.3"),
)
BY_NAME: Dict[str, Cell] = {c.name: c for c in CELLS}


def default_cells() -> List[Cell]:
    return [c for c in CELLS if not c.optional]


def single_cells() -> List[Cell]:
    return [c for c in default_cells() if c.kind != "combo"]


def select(spec: str) -> List[Cell]:
    """'single', 'all' (the 31 default cells), or comma-separated names."""
    if spec == "single":
        return single_cells()
    if spec == "all":
        return default_cells()
    out = []
    for name in (s.strip() for s in spec.split(",") if s.strip()):
        if name not in BY_NAME:
            raise KeyError("unknown cell {}".format(name))
        out.append(BY_NAME[name])
    return out


def load_combo_levels(path: Optional[str]) -> Optional[Dict[str, str]]:
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return {str(k): v for k, v in json.load(f).items() if not str(k).startswith("_")}


def resolve_ops(cell: Cell, levels: Optional[Dict[str, str]]) -> List[Op]:
    if cell.kind != "combo":
        return list(cell.ops)
    if not levels:
        raise ComboLevelsMissing("{} needs combo levels (Q79): a file mapping each team axis to one single cell".format(
            cell.name))
    ops = []
    for axis in cell.axes:
        rep = BY_NAME.get(levels.get(str(axis), ""))
        if rep is None or rep.kind != "built" or rep.team_axis != axis or not rep.ops:
            raise ValueError("combo level for axis {} must name a single built cell of that axis, got {}".format(
                axis, levels.get(str(axis))))
        ops.extend(rep.ops)
    return sorted(ops, key=lambda o: OP_ORDER.index(o.kind))


def combo_tasks(cell: Cell, levels: Dict[str, str]) -> Tuple[int, ...]:
    tasks = set(range(10))
    for axis in cell.axes:
        tasks &= set(BY_NAME[levels[str(axis)]].tasks)
    return tuple(sorted(tasks))
