"""BDDL task files as s-expressions: parse, edit, render; and LIBERO-PRO's planar shift rule (research R4).

Standard library only, Python 3.8 syntax. Number tokens keep their original text, so an unedited region renders exactly as
it was read; edited regions are written with `repr(float)`.
"""

import copy
import re
from typing import Dict, List, Optional, Sequence, Tuple

Rect = Tuple[float, float, float, float]  # x_min, y_min, x_max, y_max

SHIFT_STEP = 0.07  # LIBERO-PRO level 0.1 moves the target region 7 cm
FAR_AWAY = 5.0  # LIBERO-PRO sends displaced objects' regions 10 m away; anything past 5 m counts as moved away


# ---------------------------------------------------------------- s-expressions
def _tokenize(text: str) -> List[str]:
    return re.findall(r"\(|\)|[^\s()]+", text)


def _read(tokens: List[str], i: int = 0):
    out = []
    while i < len(tokens):
        t = tokens[i]
        if t == "(":
            sub, i = _read(tokens, i + 1)
            out.append(sub)
        elif t == ")":
            return out, i + 1
        else:
            out.append(t)
            i += 1
    return out, i


def to_tree(text: str) -> list:
    tree, _ = _read(_tokenize(text))
    if len(tree) != 1 or not isinstance(tree[0], list) or tree[0][0] != "define":
        raise ValueError("not a BDDL define form")
    return tree[0]


def _section(tree: list, key: str) -> Optional[list]:
    for item in tree:
        if isinstance(item, list) and item and item[0] == key:
            return item
    return None


# ---------------------------------------------------------------- render (LIBERO's layout)
def render(tree: list) -> str:
    lines = ["(define ({})".format(" ".join(_section_or_problem(tree)))]
    for item in tree[1:]:
        if not isinstance(item, list) or item[0] == "problem":
            continue
        key = item[0]
        if key in (":domain", ":language"):
            lines.append("  ({})".format(" ".join(item)))
        elif key == ":regions":
            lines.append("    (:regions")
            for reg in item[1:]:
                lines.extend(_render_region(reg))
            lines.append("    )")
            lines.append("")
        elif key == ":fixtures":
            lines.append("  (:fixtures")
            lines.extend("    " + l for l in _object_lines(item[1:]))
            lines.append("  )")
            lines.append("")
        elif key == ":objects":
            lines.append("  (:objects")
            lines.extend("    " + l for l in _object_lines(item[1:]))
            lines.append("  )")
            lines.append("")
        elif key == ":obj_of_interest":
            lines.append("  (:obj_of_interest")
            lines.extend("    " + o for o in item[1:])
            lines.append("  )")
            lines.append("")
        elif key == ":init":
            lines.append("  (:init")
            lines.extend("    " + _flat(s) for s in item[1:])
            lines.append("  )")
            lines.append("")
        elif key == ":goal":
            lines.append("  (:goal")
            lines.extend("    " + _flat(s) for s in item[1:])
            lines.append("  )")
            lines.append("")
        else:
            lines.append("  " + _flat(item))
    lines.append(")")
    return "\n".join(lines) + "\n"


def _section_or_problem(tree: list) -> List[str]:
    prob = _section(tree, "problem")
    return prob if prob else ["problem", "unnamed"]


def _flat(x) -> str:
    if isinstance(x, list):
        return "(" + " ".join(_flat(y) for y in x) + ")"
    return x


def _render_region(reg: list) -> List[str]:
    out = ["      ({}".format(reg[0])]
    for part in reg[1:]:
        if part[0] == ":ranges":
            out.append("          (:ranges (")
            for r in part[1]:
                out.append("              " + _flat(r))
            out.append("            )")
            out.append("          )")
        elif part[0] == ":yaw_rotation":
            out.append("          (:yaw_rotation (")
            for r in part[1]:
                out.append("              " + _flat(r))
            out.append("            )")
            out.append("          )")
        else:
            out.append("          " + _flat(part))
    out.append("      )")
    return out


def _object_lines(tokens: Sequence[str]) -> List[str]:
    lines, names, i = [], [], 0
    while i < len(tokens):
        if tokens[i] == "-":
            lines.append("{} - {}".format(" ".join(names), tokens[i + 1]))
            names, i = [], i + 2
        else:
            names.append(tokens[i])
            i += 1
    return lines


# ---------------------------------------------------------------- reading
def _object_groups(tree: list) -> List[Tuple[List[str], str]]:
    toks = _section(tree, ":objects")[1:]
    groups, names, i = [], [], 0
    while i < len(toks):
        if toks[i] == "-":
            groups.append((names, toks[i + 1]))
            names, i = [], i + 2
        else:
            names.append(toks[i])
            i += 1
    return groups


def _regions(tree: list) -> Dict[str, Optional[Rect]]:
    out = {}
    for reg in _section(tree, ":regions")[1:]:
        rng = [p for p in reg[1:] if p[0] == ":ranges"]
        out[reg[0]] = tuple(float(v) for v in rng[0][1][0]) if rng else None
    return out


def parse(text: str) -> dict:
    tree = to_tree(text)
    goal = _section(tree, ":goal")[1]
    goal_preds = goal[1:] if goal[0].lower() == "and" else [goal]
    return {
        "language": " ".join(_section(tree, ":language")[1:]),
        "regions": _regions(tree),
        "objects": [(n, cat) for names, cat in _object_groups(tree) for n in names],
        "placements": [(s[1], s[2]) for s in _section(tree, ":init")[1:] if s[0].lower() == "on"],
        "goal_objects": [p[1] for p in goal_preds],
        "goal_regions": [p[2] for p in goal_preds],
        "obj_of_interest": list(_section(tree, ":obj_of_interest")[1:]),
    }


def target_instance(parsed: dict) -> str:
    """The first goal object; a goal over several objects must name copies of one kind."""
    goal = parsed["goal_objects"]
    if len({dict(parsed["objects"])[o] for o in goal}) != 1:
        raise ValueError("expected one kind of goal object, got {}".format(goal))
    return goal[0]


CONTAIN_SUFFIX = "_contain_region"


def container_instance(parsed: dict) -> str:
    """The object the target goes into: the goal region is `<instance>_contain_region` (basket_1, or red_basket_1 in
    LIBERO-PRO's Obj files)."""
    regions = set(parsed["goal_regions"])
    if len(regions) != 1 or not next(iter(regions)).endswith(CONTAIN_SUFFIX):
        raise ValueError("expected one *_contain_region goal region, got {}".format(sorted(regions)))
    return next(iter(regions))[: -len(CONTAIN_SUFFIX)]


# ---------------------------------------------------------------- edits (each returns new text)
def _set_objects(tree: list, groups: List[Tuple[List[str], str]]) -> None:
    sec = _section(tree, ":objects")
    del sec[1:]
    for names, cat in groups:
        if names:
            sec.extend(list(names) + ["-", cat])


def retype(text: str, instance: str, category: str) -> str:
    tree = to_tree(text)
    groups = []
    for names, cat in _object_groups(tree):
        if instance in names:
            if len(names) != 1:
                raise ValueError("{} shares a line with {}; retype a single instance only".format(instance, names))
            groups.append(([instance], category))
        else:
            groups.append((names, cat))
    _set_objects(tree, groups)
    return render(tree)


def _replace_token(x, old: str, new: str):
    if isinstance(x, list):
        return [_replace_token(y, old, new) for y in x]
    return new if x == old else x


def rename(text: str, old: str, new: str) -> str:
    return render(_replace_token(to_tree(text), old, new))


def set_language(text: str, language: str) -> str:
    tree = to_tree(text)
    sec = _section(tree, ":language")
    del sec[1:]
    sec.extend(language.split())
    return render(tree)


def _fmt(v: float) -> str:
    return repr(float(v))


def add_object(text: str, instance: str, category: str, region: str, rect: Rect) -> str:
    tree = to_tree(text)
    regs = _section(tree, ":regions")
    entry = [region, [":target", "floor"], [":ranges", [[_fmt(v) for v in rect]]]]
    floor_idx = [i for i, r in enumerate(regs) if i > 0 and [":target", "floor"] in r[1:]]
    regs.insert(floor_idx[-1] + 1 if floor_idx else len(regs), entry)
    groups = _object_groups(tree)
    for names, cat in groups:
        if cat == category:
            names.append(instance)
            break
    else:
        groups.append(([instance], category))
    _set_objects(tree, groups)
    init = _section(tree, ":init")
    init.append(["On", instance, "floor_" + region])
    return render(tree)


def require_all(text: str, instances: Sequence[str]) -> str:
    """The goal becomes: every one of these objects is in the container (LIBERO checks all goal atoms)."""
    p = parse(text)
    container = container_instance(p)
    tree = to_tree(text)
    _section(tree, ":goal")[1:] = [["And"] + [["In", o, container + CONTAIN_SUFFIX] for o in instances]]
    _section(tree, ":obj_of_interest")[1:] = list(instances) + [container]
    return render(tree)


def remove_object(text: str, instance: str) -> str:
    tree = to_tree(text)
    _set_objects(tree, [([n for n in names if n != instance], cat) for names, cat in _object_groups(tree)])
    init = _section(tree, ":init")
    init[1:] = [s for s in init[1:] if instance not in s[1:]]
    ooi = _section(tree, ":obj_of_interest")
    ooi[1:] = [o for o in ooi[1:] if o != instance]
    return render(tree)


def set_region(text: str, region: str, rect: Rect) -> str:
    tree = to_tree(text)
    for reg in _section(tree, ":regions")[1:]:
        if reg[0] == region:
            for part in reg[1:]:
                if part[0] == ":ranges":
                    part[1] = [[_fmt(v) for v in rect]]
                    return render(tree)
    raise KeyError(region)


# ---------------------------------------------------------------- LIBERO-PRO planar shift
def _overlap(a: Rect, b: Rect) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def rect_centre(rect: Rect) -> Tuple[float, float]:
    return ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)


def region_of(parsed: dict, instance: str) -> str:
    reg = dict(parsed["placements"])[instance]
    if not reg.startswith("floor_"):
        raise ValueError("{} is not placed on a floor region ({})".format(instance, reg))
    return reg[len("floor_"):]


def shift_plan(text: str, level: int) -> dict:
    """Where LIBERO-PRO's `temp_x0.<level>` puts the target region (7 cm per level towards the table centre).

    `overlapping` lists objects whose start region overlaps the new target region. It is a diagnostic only: LIBERO-PRO's
    generator is not public and its removals differ from region overlap in 4 of 30 files, so `apply_shift` takes the
    removals from the LIBERO-PRO file itself.
    """
    p = parse(text)
    target = target_instance(p)
    t_reg = region_of(p, target)
    before = p["regions"][t_reg]
    centre_x = (before[0] + before[2]) / 2
    dx = SHIFT_STEP * level * (1.0 if centre_x < 0 else -1.0)
    after = (before[0] + dx, before[1], before[2] + dx, before[3])
    overlapping = []
    for obj, reg in p["placements"]:
        if obj == target or not reg.startswith("floor_"):
            continue
        rect = p["regions"].get(reg[len("floor_"):])
        if rect is not None and _overlap(after, rect):
            overlapping.append(obj)
    return {"target": target, "region": t_reg, "dx": dx, "target_region_before": before,
            "target_region_after": after, "overlapping": overlapping}


def apply_shift(text: str, level: int, libero_pro_text: str) -> Tuple[str, dict]:
    """Moves the target region as LIBERO-PRO does and removes the objects that LIBERO-PRO's file for the same task and
    level sends off the table. Raises if the LIBERO-PRO file is for another task or puts the target elsewhere."""
    plan = shift_plan(text, level)
    pro = parse(libero_pro_text)
    if target_instance(pro) != plan["target"]:
        raise ValueError("LIBERO-PRO file is for {}, not {}".format(target_instance(pro), plan["target"]))
    pro_rect = pro["regions"][region_of(pro, plan["target"])]
    if max(abs(a - b) for a, b in zip(pro_rect, plan["target_region_after"])) > 1e-9:
        raise ValueError("LIBERO-PRO puts the target at {}, rule gives {}".format(pro_rect, plan["target_region_after"]))
    plan["removed"] = sorted(moved_away(pro))
    out = set_region(text, plan["region"], plan["target_region_after"])
    for obj in plan["removed"]:
        out = remove_object(out, obj)
    return out, plan


def moved_away(parsed: dict) -> List[str]:
    """Objects whose start region LIBERO-PRO put far off the table."""
    out = []
    for obj, reg in parsed["placements"]:
        rect = parsed["regions"].get(reg[len("floor_"):]) if reg.startswith("floor_") else None
        if rect is not None and max(abs(v) for v in rect) > FAR_AWAY:
            out.append(obj)
    return out


def clone(text: str) -> str:
    return render(copy.deepcopy(to_tree(text)))
