"""Executable, clipped relative edits on rectangular binary grids with public button groups."""
from collections import Counter, defaultdict
import json
import re


def validate_layout(layout):
    if not isinstance(layout, dict) or set(layout) != {"rows", "columns", "buttons", "groups"}:
        raise ValueError("Expected rectangular geometry, ordered buttons and one group per button")
    rows, cols, buttons, groups = (layout[k] for k in ("rows", "columns", "buttons", "groups"))
    if (type(rows) is not int or type(cols) is not int or min(rows, cols) < 1
            or not isinstance(buttons, str) or rows * cols != len(buttons) or len(set(buttons)) != len(buttons)
            or not isinstance(groups, list) or len(groups) != len(buttons)
            or any(not isinstance(g, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", g) for g in groups)):
        raise ValueError("Invalid grid geometry or button group mapping")


def public_layout(contract):
    for line in contract.splitlines():
        if not line.lstrip().startswith("{"):
            continue
        try:
            raw = json.loads(line)
            tiles = sorted(raw["tiles"], key=lambda t: (t["row"], t["column"]))
            cols = raw["columns"]
            layout = {"rows": raw["rows"], "columns": cols, "buttons": raw["state_order"],
                      "groups": [t["glyph"] for t in tiles]}
            validate_layout(layout)
            for i, tile in enumerate(tiles):
                r, c = divmod(i, cols)
                if (r + 1, c + 1, layout["buttons"][i]) != (tile["row"], tile["column"], tile["button"]):
                    raise ValueError("Unsupported cell order")
            return layout
        except (KeyError, TypeError, ValueError):
            continue
    return None


def offsets(layout, index):
    row, col = divmod(index, layout["columns"])
    return {f"{r-row},{c-col}": r * layout["columns"] + c
            for r in range(layout["rows"]) for c in range(layout["columns"])}


def validate_program(program):
    if not isinstance(program, dict) or set(program) != {"layout", "flips"}:
        raise ValueError("Expected a layout and conditional relative edits")
    layout, flips = program["layout"], program["flips"]
    validate_layout(layout)
    if not isinstance(flips, dict) or set(flips) != set(layout["groups"]):
        raise ValueError("Supply a rule for every public group")
    for group, cases in flips.items():
        if not isinstance(cases, dict) or set(cases) != {"0", "1"}:
            raise ValueError(f"Supply both pre-click cases for {group}")
        reachable = {off for i, g in enumerate(layout["groups"]) if g == group for off in offsets(layout, i)}
        for edits in cases.values():
            if (not isinstance(edits, list) or any(not isinstance(e, str) or e not in reachable for e in edits)
                    or len(edits) != len(set(edits))):
                raise ValueError(f"Use distinct reachable offsets in {group}")


def binary_board(value, size):
    return isinstance(value, str) and len(value) == size and not (set(value) - {"0", "1"})


def execute(board, button, program):
    layout = program["layout"]
    buttons = layout["buttons"]
    if not binary_board(board, len(buttons)) or not isinstance(button, str) or len(button) != 1 or button not in buttons:
        raise ValueError("Expected a full binary grid and a public button")
    index = buttons.index(button)
    cells = offsets(layout, index)
    result = list(board)
    for offset in program["flips"][layout["groups"][index]][board[index]]:
        if offset in cells:
            i = cells[offset]
            result[i] = "1" if board[i] == "0" else "0"
    return "".join(result)


def observations(layout, evidence, transition_input=None):
    """Summarize only verified, prefix-visible pairs. Keep edge-clipped effects distinguishable."""
    size = len(layout["buttons"])
    if not evidence or any(o["relation"] != "eq" or not binary_board(o["value"], size) for o in evidence):
        return None
    names = evidence[0]["context"]
    boards = [k for k in names if (transition_input is None or k == transition_input)
              and all(binary_board(o["context"].get(k), size) for o in evidence)]
    actions = [k for k in names if all(o["context"].get(k) in tuple(layout["buttons"]) for o in evidence)]
    if len(boards) != 1 or len(actions) != 1 or boards == actions:
        return None
    board_key, button_key = boards[0], actions[0]
    counts = Counter()
    coverage = defaultdict(dict)
    examples = {}
    for o in evidence:
        before, button = o["context"][board_key], o["context"][button_key]
        index = layout["buttons"].index(button)
        condition = layout["groups"][index], before[index]
        cells = offsets(layout, index)
        changed = tuple(off for off, i in cells.items() if before[i] != o["value"][i])
        key = (*condition, button, changed)
        counts[key] += 1
        examples.setdefault(key, o["source"])
        for off, i in cells.items():
            flipped = before[i] != o["value"][i]
            if coverage[condition].setdefault(off, flipped) != flipped:
                # A fixed flip mask for this condition cannot explain the measured effects.
                return None
    missing = []
    for group in sorted(set(layout["groups"])):
        reachable = {off for i, g in enumerate(layout["groups"]) if g == group for off in offsets(layout, i)}
        for bit in "01":
            if reachable - coverage[group, bit].keys():
                missing.append([group, bit])
    records = [{"group": g, "old": bit, "button": b, "changed_offsets": list(changes),
                "count": n, "source": examples[(g, bit, b, changes)]}
               for (g, bit, b, changes), n in sorted(counts.items())]
    return board_key, button_key, records, missing


def describe_offset(offset):
    dr, dc = map(int, offset.split(","))
    if not dr and not dc:
        return "clicked cell"
    parts = []
    if dr:
        parts.append(f"{abs(dr)} {'row' if abs(dr) == 1 else 'rows'} {'down' if dr > 0 else 'up'}")
    if dc:
        parts.append(f"{abs(dc)} {'column' if abs(dc) == 1 else 'columns'} {'right' if dc > 0 else 'left'}")
    return "cell " + " and ".join(parts)


def fit_edits(layout, records, grouping, condition):
    """Fill an edit program from witnesses under the model's selected sharing assumptions."""
    if grouping not in ("all_buttons", "glyph") or condition not in ("unconditional", "original_clicked_bit"):
        raise ValueError("Unknown grouping or branching rule")

    def branch(glyph, bit):
        return (glyph if grouping == "glyph" else "*", bit if condition == "original_clicked_bit" else "*")

    witnesses = defaultdict(dict)
    for row in records:
        facts = witnesses[branch(row["group"], row["old"])]
        cells = offsets(layout, layout["buttons"].index(row["button"]))
        for off in cells:
            flip = off in row["changed_offsets"]
            previous, source = facts.setdefault(off, (flip, row["source"]))
            if previous != flip:
                raise ValueError(f"{source} and {row['source']} disagree about in-bounds offset {off} in "
                                 f"the same branch of {grouping}/{condition}. Separate these conditions.")
    flips = {}
    for group in sorted(set(layout["groups"])):
        cases = {}
        for bit in "01":
            facts = witnesses[branch(group, bit)]
            reachable = {off for i, g in enumerate(layout["groups"]) if g == group for off in offsets(layout, i)}
            if reachable - facts.keys():
                raise ValueError(f"Unobserved in-bounds effects remain for {group} with original bit {bit}")
            cases[bit] = sorted(off for off in reachable if facts[off][0])
        flips[group] = cases
    return {"layout": layout, "flips": flips}


def describe_program(program):
    layout = program["layout"]
    buttons, cols = layout["buttons"], layout["columns"]
    rows = [" ".join(buttons[i:i + cols]) for i in range(0, len(buttons), cols)]
    lines = ["1. Read the board row by row (" + " / ".join(rows) + ").",
             "2. Locate the clicked button and read its bit on the original board.",
             "3. Use its glyph and original bit to select the cells to flip from the table.",
             "4. Skip positions outside the grid. Flip all selected bits simultaneously (0 ↔ 1), "
             "keep every other bit, and read out the new board in the same order.", "",
             "| Glyph | Buttons | Flip when the original bit is 0 | Flip when the original bit is 1 |",
             "|---|---|---|---|"]
    for group, cases in sorted(program["flips"].items()):
        buttons_in_group = ", ".join(b for b, g in zip(buttons, layout["groups"]) if g == group)
        labels = [", ".join(describe_offset(e) for e in sorted(cases[bit], key=lambda s: (s != "0,0", s)))
                  or "none" for bit in "01"]
        lines.append(f"| {group} | {buttons_in_group} | {labels[0]} | {labels[1]} |")
    return lines
