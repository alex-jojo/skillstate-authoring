"""Small JSON expression language for public records and executable predictions."""
from itertools import combinations
import json
import operator


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class Unobserved(ValueError):
    """The supplied record does not provide a value of the expected type."""


ARITY = {"literal": 1, "not": 1, "length": 1, "if": 3, "swap": 3,
         "eq": 2, "and": 2, "or": 2, "contains": 2, "pluck": 2, "at": 2,
         "plus": 2, "minus": 2, "lt": 2, "list": None}


def validate(expr, roots):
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
        if op != "literal":
            for arg in args:
                validate(arg, roots)
    elif isinstance(expr, dict):
        raise ValueError("Wrap constant objects in a literal expression")


def truth(value):
    if type(value) is not bool:
        raise Unobserved("Expected a Boolean")
    return value


def item(value, key):
    if isinstance(value, dict) and isinstance(key, str) and key in value:
        return value[key]
    if isinstance(value, list) and type(key) is int and 0 <= key < len(value):
        return value[key]
    raise Unobserved(f"Missing field or position: {key}")


def evaluate(expr, env):
    if isinstance(expr, str) and expr.startswith("$"):
        value = env
        for part in expr[1:].split("."):
            value = item(value, part)
        return value
    if not isinstance(expr, list):
        return expr
    op, *args = expr
    if op == "literal":
        return args[0]
    if op == "if":
        branch = args[1] if truth(evaluate(args[0], env)) else args[2]
        return evaluate(branch, env)
    if op == "and":
        return truth(evaluate(args[0], env)) and truth(evaluate(args[1], env))
    if op == "or":
        return truth(evaluate(args[0], env)) or truth(evaluate(args[1], env))
    values = [evaluate(arg, env) for arg in args]
    if op == "list":
        return values
    first = values[0]
    if op == "not":
        return not truth(first)
    if op == "length" and isinstance(first, (dict, str, list)):
        return len(first)
    if op == "eq":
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
    raise Unobserved(f"Invalid operand type for {op}")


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
