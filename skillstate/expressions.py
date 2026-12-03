"""Small JSON expression language for public records and executable predictions."""
from itertools import combinations
import json
import operator

from . import grid_edits


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class Unobserved(ValueError):
    """The supplied record does not provide a value of the expected type."""


class OperandTypeError(Unobserved):
    """An evaluated expression received an incompatible JSON type."""


def json_type(value):
    return {bool: "boolean", int: "number", float: "number", str: "string",
            list: "array", dict: "object", type(None): "null"}[type(value)]


def check_comparison(left, right):
    if left and right and left != right and "null" not in (left, right):
        raise OperandTypeError(f"eq compares incompatible types: {left} and {right}")


ARITY = {"literal": 1, "not": 1, "length": 1, "if": 3, "swap": 3,
         "eq": 2, "and": 2, "or": 2, "contains": 2, "pluck": 2, "at": 2,
         "plus": 2, "minus": 2, "lt": 2, "list": None, "grid_edits": 3}

OPERAND_TYPES = {"if": ("boolean", None, None), "and": ("boolean", "boolean"),
                 "or": ("boolean", "boolean"), "not": ("boolean",),
                 "pluck": ("array", None), "swap": ("array", "number", "number"),
                 "plus": ("number", "number"), "minus": ("number", "number"),
                 "lt": ("number", "number")}


def validate(expr, roots, expected=None):
    """Validate syntax and any types known before a record is available."""
    kind = None
    if isinstance(expr, str) and expr.startswith("$"):
        parts = expr[1:].split(".")
        if parts[0] not in roots or not all(parts):
            raise ValueError(f"Invalid reference {expr}")
    elif isinstance(expr, list):
        if not expr or not isinstance(expr[0], str) or expr[0] not in ARITY:
            raise ValueError(f"Unknown expression: {expr}")
        op, *args = expr
        if ARITY[op] is not None and len(args) != ARITY[op]:
            raise ValueError(f"Wrong argument count for {op}")
        if op == "literal":
            kind = json_type(args[0])
        elif op == "grid_edits":
            board, button, program = args
            validate(board, roots, "string")
            validate(button, roots, "string")
            if not isinstance(program, list) or len(program) != 2 or program[0] != "literal":
                raise ValueError("Grid edits require a literal program")
            grid_edits.validate_program(program[1])
            kind = "string"
        else:
            operands = OPERAND_TYPES.get(op, (None,) * len(args))
            types = [validate(arg, roots, wanted) for arg, wanted in zip(args, operands)]
            if op == "eq":
                check_comparison(*types)
            if op in ("eq", "not", "and", "or", "lt", "contains"):
                kind = "boolean"
            elif op in ("list", "pluck", "swap"):
                kind = "array"
            elif op in ("plus", "minus", "length"):
                kind = "number"
            elif op == "if" and types[1] == types[2]:
                kind = types[1]
    elif isinstance(expr, dict):
        raise ValueError("Wrap constant objects in a literal expression")
    else:
        kind = json_type(expr)
    if expected and kind and kind != expected:
        raise OperandTypeError(f"Expected {expected}, got {kind} in {canonical(expr)}")
    return kind


def truth(value):
    if type(value) is not bool:
        raise OperandTypeError("Expected a Boolean")
    return value


def item(value, key):
    if isinstance(value, dict) and isinstance(key, str) and key in value:
        return value[key]
    if isinstance(value, list) and type(key) is int and 0 <= key < len(value):
        return value[key]
    raise Unobserved(f"Missing field or position: {key}")


def evaluate(expr, env, *, check_types=False):
    if isinstance(expr, str) and expr.startswith("$"):
        value = env
        for part in expr[1:].split("."):
            value = item(value, part)
        return value
    if not isinstance(expr, list):
        return expr
    op, *args = expr
    def operand(arg):
        return evaluate(arg, env, check_types=check_types)

    if op == "literal":
        return args[0]
    if op == "if":
        branch = args[1] if truth(operand(args[0])) else args[2]
        return operand(branch)
    if op == "and":
        return truth(operand(args[0])) and truth(operand(args[1]))
    if op == "or":
        return truth(operand(args[0])) or truth(operand(args[1]))
    values = [operand(arg) for arg in args]
    if op == "list":
        return values
    first = values[0]
    if op == "grid_edits":
        try:
            return grid_edits.execute(*values)
        except ValueError as exc:
            raise OperandTypeError(str(exc)) from exc
    if op == "not":
        return not truth(first)
    if op == "length" and isinstance(first, (dict, str, list)):
        return len(first)
    if op == "eq":
        if check_types:
            check_comparison(json_type(first), json_type(values[1]))
        return canonical(first) == canonical(values[1])
    if op == "at":
        return item(first, values[1])
    if op == "pluck" and isinstance(first, list):
        return [item(v, values[1]) for v in first]
    if op == "contains":
        if isinstance(first, list):
            return any(canonical(v) == canonical(values[1]) for v in first)
        if isinstance(first, (str, dict)) and isinstance(values[1], str):
            return values[1] in first
    if op == "swap" and isinstance(first, list):
        i, j = values[1:]
        result = first.copy()
        result[i], result[j] = item(first, j), item(first, i)
        return result
    if op in ("lt", "plus", "minus") and all(type(x) in (int, float) for x in values):
        return {"lt": operator.lt, "plus": operator.add, "minus": operator.sub}[op](*values)
    raise OperandTypeError(f"Invalid operand type for {op}: {', '.join(json_type(v) for v in values)}")


def field_path(expr):
    """Recognize a direct reference, including literal-key/index access."""
    if isinstance(expr, str) and expr.startswith("$"):
        return tuple(expr[1:].split("."))
    if isinstance(expr, list) and expr[0] == "at":
        _, collection, key = expr
        quoted = isinstance(key, list) and key[0] == "literal"
        if quoted:
            key = key[1]
        if type(key) is int or (isinstance(key, str) and (quoted or not key.startswith("$"))):
            path = field_path(collection)
            if path:
                return (*path, key)
    return ()


def project_field(collection, key):
    """Keep the original event address when projecting through a computed list."""
    if isinstance(collection, list):
        if collection[0] == "list" and type(key) is int and 0 <= key < len(collection) - 1:
            return collection[key + 1]
        if collection[0] == "pluck" and type(key) is int:
            return project_field(project_field(collection[1], key), collection[2])
        if collection[0] == "if":
            _, test, yes, no = collection
            return ["if", test, project_field(yes, key), project_field(no, key)]
    return ["at", collection, key]


def evidence_paths(expr, env=None):
    """Find source fields in a claim. With an environment, follow the executed branch."""
    path = field_path(expr)
    if path:
        return {path}
    if not isinstance(expr, list) or expr[0] == "literal":
        return set()
    op, *args = expr
    if op in ("eq", "minus", "lt"):
        left, right = args
        left_field = field_path(left)
        if canonical(left) == canonical(right) or (left_field and left_field == field_path(right)):
            return set()
    if op == "if":
        test, yes, no = args
        if canonical(yes) == canonical(no):
            return evidence_paths(yes, env)
        if type(test) is bool or env is not None:
            branch = yes if truth(evaluate(test, env)) else no
            args = [test, branch]
    if op in ("and", "or"):
        stop = op == "or"
        left, right = args
        if (any(arg is stop for arg in args) or canonical(left) == canonical(["not", right])
                or canonical(right) == canonical(["not", left])):
            return set()
        if env is not None and truth(evaluate(args[0], env)) is stop:
            args = args[:1]
    if op == "at" and isinstance(args[0], list) and args[0][0] == "list" and type(args[1]) is int:
        elements = args[0][1:]
        if 0 <= args[1] < len(elements):
            return evidence_paths(elements[args[1]], env)
        return set()
    if op == "at" and env is not None:
        collection, key = args
        parent = field_path(collection)
        if parent:
            return {(*parent, evaluate(key, env))} | evidence_paths(key, env)
    return set().union(*(evidence_paths(arg, env) for arg in args))


def boolean_functions(features, max_inputs):
    """Enumerate each Boolean function depending on at most 0, 1 or 2 inputs once."""
    yield False
    yield True
    refs = ["$context." + name for name in features]
    if max_inputs >= 1:
        for ref in refs:
            yield ref
            yield ["not", ref]
    if max_inputs == 2:
        for a, b in combinations(refs, 2):
            for left in (a, ["not", a]):
                for right in (b, ["not", b]):
                    yield ["and", left, right]
                    yield ["or", left, right]
            yield ["eq", a, b]
            yield ["not", ["eq", a, b]]


def describe(expr):
    if isinstance(expr, str) and expr.startswith("$context."):
        return expr.removeprefix("$context.")
    if isinstance(expr, str) and expr.startswith("$"):
        return expr[1:]
    if not isinstance(expr, list):
        return canonical(expr)
    op, *args = expr
    if op == "literal":
        return canonical(args[0])
    text = [describe(arg) for arg in args]
    infix = {"and": "AND", "or": "OR", "eq": "=", "lt": "<", "plus": "+", "minus": "-"}
    if op in infix:
        return f"({text[0]} {infix[op]} {text[1]})"
    if op == "not":
        return f"NOT {text[0]}"
    if op == "if":
        return f"(if {text[0]} then {text[1]} else {text[2]})"
    if op == "swap":
        return f"swap positions {text[1]} and {text[2]} (zero-based) in {text[0]}"
    return f"{op}({', '.join(text)})"
