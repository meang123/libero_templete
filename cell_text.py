"""The BDDL text of one template cell for one LIBERO-Object task (the scene's objects, categories, regions, instruction).

Positions per start state are set later in the simulator (`scene_build.py`); this module only decides what is in the
scene. Standard library only, Python 3.8 syntax.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import bddl_ops as B
import template_cells as T
from template_cells import Op

HUE_FMT = "{}_hue{:03d}"
HOW_MANY = {2: "both", 3: "all three"}  # as LIBERO-10's "put both moka pots on the stove" (D-176)


def _language_name(category: str) -> str:
    return category.replace("_", " ")


def workspace_rect(parsed: dict) -> B.Rect:
    """Union of the start regions of all objects: the floor area LIBERO itself uses for this scene."""
    rects = [parsed["regions"][B.region_of(parsed, o)] for o, r in parsed["placements"] if r.startswith("floor_")]
    return (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))


def cell_bddl(official: str, task: T.Task, ops: Sequence[Op],
              shift_texts: Optional[Dict[int, str]] = None) -> Tuple[str, dict]:
    """Applies the ops (already in template_cells.OP_ORDER) to the official task text.

    Returns the text and `info`: target instance, success objects (target and its copies), source_of (new instance ->
    official instance or None), mesh_changed (instances whose shape differs from the official one), new_objects, support,
    removed, distractors before/after, shift_dx, language (the BDDL's own sentence) and prompt (what the policy gets:
    LIBERO's file-name style, unchanged unless the target type or the number of targets changes).
    """
    text = official
    p0 = B.parse(official)
    target = B.target_instance(p0)
    if target != task.target_instance:
        raise ValueError("{} has target {}, expected {}".format(task.stem, target, task.target_instance))
    source_of = {n: n for n, _ in p0["objects"]}
    info = {"mesh_changed": [], "new_objects": [], "support": None, "removed": [], "shift_dx": 0.0,
            "prompt": task.prompt}
    noun = _language_name(task.target_category)
    distractors = [n for n, _ in p0["objects"] if n not in (target, "basket_1")]
    info["distractors_before"] = list(distractors)
    ws = workspace_rect(p0)
    for op in ops:
        if op.kind == "shift":
            if not shift_texts or op.arg not in shift_texts:
                raise ValueError("shift level {} needs LIBERO-PRO's temp_x0.{} file".format(op.arg, op.arg))
            text, plan = B.apply_shift(text, op.arg, shift_texts[op.arg])
            info["removed"] = plan["removed"]
            info["shift_dx"] = plan["dx"]
            for o in plan["removed"]:
                source_of.pop(o)
            distractors = [d for d in distractors if d not in plan["removed"]]
        elif op.kind == "distractors" and op.arg == "keep2":
            p = B.parse(text)
            tx, ty = B.rect_centre(p["regions"][B.region_of(p, target)])

            def d2(o):
                cx, cy = B.rect_centre(p["regions"][B.region_of(p, o)])
                return ((cx - tx) ** 2 + (cy - ty) ** 2, o)

            keep = sorted(distractors, key=d2)[:2]
            for o in distractors:
                if o not in keep:
                    text = B.remove_object(text, o)
                    source_of.pop(o)
            info["removed"] = info["removed"] + [o for o in distractors if o not in keep]
            distractors = keep
        elif op.kind == "distractors" and op.arg == "add3":
            present = {c for _, c in B.parse(text)["objects"]}
            for k, cat in enumerate([g for g in T.GROCERIES if g not in present][:3]):
                name = cat + "_1"
                text = B.add_object(text, name, cat, "extra_{}".format(k), ws)
                source_of[name] = None
                info["new_objects"].append(name)
                distractors.append(name)
        elif op.kind == "new_type":
            cat = T.new_type_for(task.idx) if op.arg == "per_task" else op.arg
            if cat in {c for _, c in B.parse(text)["objects"]}:
                raise ValueError("{} is already in the scene".format(cat))
            new = cat + "_1"
            text = B.retype(B.rename(text, target, new), new, cat)
            noun = _language_name(cat)
            text = B.set_language(text, "Pick the {} and place it in the basket".format(noun))
            info["prompt"] = "pick up the {} and place it in the basket".format(noun)
            source_of[new] = source_of.pop(target)
            info["mesh_changed"].append(new)
            target = new
        elif op.kind == "design":
            text = B.retype(text, target, op.arg)
            info["mesh_changed"].append(target)
        elif op.kind == "hue":
            cat = dict(B.parse(text)["objects"])[target]
            text = B.retype(text, target, HUE_FMT.format(cat, op.arg))
        elif op.kind == "copies":
            cat = dict(B.parse(text)["objects"])[target]
            base = target[: target.rindex("_")]
            copies = ["{}_{}".format(base, k) for k in range(2, op.arg + 1)]
            for k, name in enumerate(copies, 2):
                text = B.add_object(text, name, cat, "copy_{}".format(k), ws)
                source_of[name] = None
                info["new_objects"].append(name)
            info["prompt"] = "put {} {}s in the basket".format(HOW_MANY[op.arg], noun)
            text = B.set_language(B.require_all(text, [target] + copies), info["prompt"])
        elif op.kind == "support":
            name = op.arg + "_1"
            text = B.add_object(text, name, op.arg, "support_region", ws)
            source_of[name] = None
            info["new_objects"].append(name)
            info["support"] = name
        elif op.kind in ("yaw", "tilt"):
            pass
        else:
            raise ValueError("unknown op {}".format(op))
    p = B.parse(text)
    info.update(target=target, success_objects=p["goal_objects"], source_of=source_of, language=p["language"],
                distractors_after=distractors)
    return text, info
