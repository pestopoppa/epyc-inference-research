"""Conservative, offline verification of scalar math answers and mismatch labels."""

import ast
import math
import operator
import re
from fractions import Fraction


DISCUSSION_4_TABLE_1_CASES = (
    ("byte_identical", "42", "42"),
    ("limit_wrapper", r"\lim_{n \to \infty} a_n = 3", "3"),
    ("trailing_prose", "12.5 (rounded to 1 decimal place)", "12.5"),
    ("fraction_style", r"\dfrac{1}{2}", r"\tfrac{1}{2}"),
    ("rounded_float", "3746.7", "3747"),
)

MISMATCHES = {"math_mismatch", "numeric_mismatch"}
BOX = re.compile(r"\\boxed\s*(?=\{)")
STYLE = re.compile(r"\\(?:text|mathrm|mathbf)\s*(?=\{)")


def _brace_end(text, start):
    depth = 0
    for index in range(start, len(text)):
        if index and text[index - 1] == "\\":
            continue
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _strip_trailing_prose(text):
    while match := re.search(r"\(([^()]*)\)$", text):
        body = match[1].strip()
        if not re.match(
            r"\\approx(?![A-Za-z])|\d+\s*h\s*\d+(?:\s*min)?$|"
            r"[A-Za-z]{2,}[,]?\s+[A-Za-z]{2,}\b",
            body,
        ):
            break
        prefix = text[:match.start()].rstrip()
        if not prefix or prefix.endswith(tuple("=+-*/^,([{")):
            break
        text = prefix
    return text


def normalize_math_answer(raw: str, *, strip_assignment: bool = True) -> str:
    """Extract the last complete box and canonicalize common answer wrappers."""
    text = raw.strip()
    boxes = []
    for match in BOX.finditer(text):
        end = _brace_end(text, match.end())
        if end is not None:
            boxes.append((match.start(), end, text[match.end() + 1:end]))
    if boxes:
        # A box nested within a later enclosing answer is not a separate answer.
        text = max(
            (box for box in boxes if not any(
                other[0] < box[0] < other[1] for other in boxes
            )), key=lambda box: box[0],
        )[2]
        text = BOX.sub("", text)
    text = re.sub(r"\\(?:left|right)\b|\$", "", text).strip()
    if strip_assignment:
        text = re.sub(
            r"^(?:\\lim(?![A-Za-z])[^=]*|[A-Za-z][\w]*(?:\([^()=]*\))?)\s*=\s*(?!=)",
            "", text, count=1,
        )
    text = re.sub(r"\\(?:q?quad(?![A-Za-z])|[,;! ])", " ", text)
    while matches := list(STYLE.finditer(text)):
        match = matches[-1]
        end = _brace_end(text, match.end())
        if end is None:
            break
        body = text[match.end() + 1:end].strip()
        if match[0].startswith(r"\text") and match.start() and re.fullmatch(
            r"[A-Za-z][A-Za-z\s.]*", body
        ) and len(body) > 1 and body != "pi":
            body = ""
        text = text[:match.start()] + body + text[end + 1:]
    text = re.split(r"(?:[,;]\s*|\s+)where\b", text, maxsplit=1, flags=re.I)[0]
    text = re.sub(r"\s+units?\b.*$", "", text, flags=re.I).strip().rstrip(".,").strip()
    text = _strip_trailing_prose(text)
    text = re.sub(r"(?:\^(?:\\circ|\{\\circ\})|°)$", "", text).rstrip()
    while text.startswith("{") and _brace_end(text, 0) == len(text) - 1:
        text = text[1:-1].strip()
    text = re.sub(r"\\[dt]frac(?![A-Za-z])", lambda _: r"\frac", text)
    text = re.sub(r"(\\sqrt)\s*([0-9])", r"\1{\2}", text)
    text = re.sub(r"(\\frac)\s*([0-9])\s*([0-9])", r"\1{\2}{\3}", text)
    text = re.sub(r"\^\{([A-Za-z0-9])\}", r"^\1", text)
    text = re.sub(r"\\(?:cdot|times)\b|[×·]", "*", text)
    return re.sub(r"\s+", "", text)


def _chain_segments(text):
    """Split only at top-level equality and approximation operators."""
    segments = []
    stack = []
    start = 0
    for match in re.finditer(r"\\approx(?![A-Za-z])|(?<![<>=!])=(?!=)|[(){}\[\],;<>]", text):
        token = match[0]
        if token in "({[":
            stack.append(token)
        elif token in ")}]":
            if not stack or stack.pop() != {")": "(", "}": "{", "]": "["}[token]:
                return [text]
        elif not stack and token in ",;<>":
            return [text]
        elif not stack and not (match.start() and text[match.start() - 1] == "\\"):
            segments.append(text[start:match.start()])
            start = match.end()
    return [text] if stack else [*segments, text[start:]]


def _expression(text):
    """Translate a small LaTeX subset to Python expression syntax."""
    def convert(fragment):
        pieces = []
        cursor = 0
        while cursor < len(fragment):
            for command, nargs in ((r"\frac", 2), (r"\sqrt", 1)):
                if not fragment.startswith(command, cursor):
                    continue
                cursor += len(command)
                args = []
                for _ in range(nargs):
                    if fragment[cursor:cursor + 1] != "{":
                        raise ValueError("Expected a braced argument")
                    end = _brace_end(fragment, cursor)
                    if end is None:
                        raise ValueError("Unclosed argument")
                    args.append(convert(fragment[cursor + 1:end]))
                    cursor = end + 1
                pieces.append(f"(({args[0]})/({args[1]}))" if nargs == 2
                              else f"sqrt({args[0]})")
                break
            else:
                pieces.append(fragment[cursor])
                cursor += 1
        return "".join(pieces)

    text = re.sub(r"\\(pi|infty|sin|cos|tan|log|ln|exp)", r"\1", text)
    text = convert(text.replace("π", "pi").replace("∞", "infty").replace("−", "-"))
    text = text.replace("{", "(").replace("}", ")").replace("^", "**")
    text = re.sub(r"\b(sin|cos|tan|ln|log|exp)(pi|e|\d+(?:\.\d+)?)(?![\w.])",
                  r"\1(\2)", text)
    return re.sub(r"(?<=[\d)])(?=(?:pi|e(?![\d+-])|sqrt\(|infty|\())", "*", text)


def _sympy_value(text, sympy):
    # Never eval or sympify a user-controlled string.
    expression = _expression(text)
    constants = {"pi": sympy.pi, "e": sympy.E, "E": sympy.E,
                 "infty": sympy.oo, "inf": sympy.oo, "infinity": sympy.oo}
    functions = {name: getattr(sympy, name) for name in
                 ("sqrt", "sin", "cos", "tan", "log", "exp", "asin", "acos", "atan")}
    functions["ln"] = sympy.log
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv}

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(expression, node)
            if re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", literal):
                return sympy.Rational(literal)
        if isinstance(node, ast.Name):
            if node.id in constants:
                return constants[node.id]
            if re.fullmatch(r"[A-Za-z]", node.id):
                return sympy.Symbol(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = visit(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if type(node.op) in binary:
                return binary[type(node.op)](left, right)
            if isinstance(node.op, ast.Pow) and right.is_number and abs(right) <= 100:
                if left.is_Rational and max(int(left.p).bit_length(), int(left.q).bit_length()) > 4096:
                    raise ValueError("Power base is too large")
                return sympy.Pow(left, right, evaluate=bool(left.is_number))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in functions and len(node.args) == 1 and not node.keywords):
            return functions[node.func.id](visit(node.args[0]))
        raise ValueError("Unsupported math expression")

    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Expression is too complex")
    return visit(tree.body)


def _numeric_value(text):
    expression = _expression(text)
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
    if re.fullmatch(number, expression):
        return Fraction(expression)
    match = re.fullmatch(rf"\(*({number})\)*/\(*({number})\)*", expression)
    if match:
        # Only accept a slash between two scalar literals with balanced grouping.
        ast.parse(expression, mode="eval")
        return Fraction(match[1]) / Fraction(match[2])
    raise ValueError("Not a numeric literal")


def math_answers_equivalent(a: str, b: str, rel_tol: float = 1e-3,
                            abs_tol: float = 1e-6) -> dict:
    norm_a, norm_b = (normalize_math_answer(value, strip_assignment=False) for value in (a, b))
    return _compare_normalized(norm_a, norm_b, rel_tol, abs_tol)


def _compare_normalized(norm_a, norm_b, rel_tol, abs_tol):
    result = {"equivalent": False, "method": "unresolved", "norm_a": norm_a,
              "norm_b": norm_b, "rel_diff": None}
    if norm_a and norm_a == norm_b:
        return dict(result, equivalent=True, method="normalized_exact")
    if not norm_a or not norm_b or max(len(norm_a), len(norm_b)) > 512:
        return result

    segments_a, segments_b = map(_chain_segments, (norm_a, norm_b))
    if len(segments_a) > 1 or len(segments_b) > 1:
        if len(segments_b) > 1:
            segments_a, segments_b = segments_b, segments_a
        if len(segments_b) == 1:
            for candidate in segments_a[1:]:
                # A chain can supply its answer expressions, never its label.
                matched = _compare_normalized(candidate, segments_b[0], 0, 0)
                if matched["equivalent"]:
                    return dict(result, equivalent=True, method=matched["method"],
                                rel_diff=matched["rel_diff"])
        return result

    allow_rounding = (rel_tol or abs_tol) and any(
        re.search(r"(?:\d\.|\.\d)", value) for value in (norm_a, norm_b)
    )

    def compare(x, y, method):
        if not allow_rounding:
            return dict(result, equivalent=x == y, method=method)
        if not (math.isfinite(x) and math.isfinite(y)):
            return result
        scale = max(abs(x), abs(y))
        difference = abs(x - y)
        relative = difference / scale if scale else 0.0
        return dict(result, equivalent=difference <= max(abs_tol, rel_tol * scale),
                    method=method, rel_diff=float(relative))

    try:
        import sympy

        ea, eb = (_sympy_value(value, sympy) for value in (norm_a, norm_b))
        if not ({sympy.nan, sympy.zoo} & {ea, eb}):
            if ea == eb or sympy.simplify(ea - eb) == 0:
                return dict(result, equivalent=True, method="sympy_symbolic", rel_diff=0.0)
            if allow_rounding and ea.is_real and eb.is_real and ea.is_finite and eb.is_finite:
                return compare(float(ea.evalf()), float(eb.evalf()), "sympy_numeric")
            return dict(result, method="sympy_symbolic")
    except Exception:
        # SymPy is optional and unsupported input must not abort dataset audits.
        pass
    try:
        return compare(_numeric_value(norm_a), _numeric_value(norm_b), "python_numeric")
    except (ValueError, SyntaxError, ArithmeticError, RecursionError):
        return result


def _is_mismatch(row):
    return any(row.get(key) in tuple(MISMATCHES) for key in
               ("reason", "rejected_reason", "mismatch_type", "error", "status"))


def _correctness(candidate, reference):
    if isinstance(candidate, dict):
        candidate = candidate.get("answer", candidate.get("solution"))
    if not isinstance(candidate, str) or not isinstance(reference, str):
        return None
    result = math_answers_equivalent(candidate, reference)
    return None if result["method"] == "unresolved" else result["equivalent"]


def _preference(row):
    chosen, rejected = row.get("chosen"), row.get("rejected")
    reference = row.get("reference_answer", row.get("ground_truth", row.get("answer")))
    chosen = row.get("chosen_answer", chosen)
    rejected = row.get("rejected_answer", rejected)
    return _correctness(chosen, reference), _correctness(rejected, reference)


def _rollouts(group):
    samples = group.get("rollouts", group.get("samples", [])) if isinstance(group, dict) else group
    reference = (group.get("reference_answer", group.get("ground_truth", group.get("answer")))
                 if isinstance(group, dict) else None)
    return [(sample, _correctness(sample, sample.get("reference_answer",
                                                    sample.get("ground_truth", reference))))
            for sample in samples]


def _advantage_flip(scored):
    if len(scored) != 2 or any(correct is None for _, correct in scored):
        return False
    (first, a), (second, b) = scored
    old_a = first.get("advantage", first.get("reward", first.get("score")))
    old_b = second.get("advantage", second.get("reward", second.get("score")))
    if _is_mismatch(first) and old_a is None:
        old_a = 0
    if _is_mismatch(second) and old_b is None:
        old_b = 0
    return (isinstance(old_a, (int, float)) and isinstance(old_b, (int, float))
            and (old_a > old_b if a < b else old_a < old_b if a > b else old_a != old_b))


def filter_preference_rows_for_dpo(rows):
    """Keep labeled math pairs only when the chosen-only win is verified."""
    kept = []
    for row in rows:
        scores = _preference(row)
        if scores in ((False, True), (True, True), (False, False)):
            continue
        if not _is_mismatch(row) or scores == (True, False):
            kept.append(row)
    return kept


def filter_rollout_groups_for_grpo(groups):
    """Keep groups with resolved math labels and stable two-sample advantages."""
    kept = []
    for group in groups:
        scored = _rollouts(group)
        if isinstance(group, dict) and _is_mismatch(group) and (
            not scored or any(correct is None for _, correct in scored)
        ):
            continue
        if any(_is_mismatch(sample) and correct is None for sample, correct in scored):
            continue
        if not _advantage_flip(scored):
            kept.append(group)
    return kept


def audit_math_mismatch_rows(rows) -> dict:
    """Audit chosen/rejected pairs, scalar rollouts and rollout groups.

    References come from reference_answer or ground_truth, with answer also
    accepted at pair/group level. Rollout rewards are binary correctness labels.
    """
    report = {"row_count": 0, "flips": 0, "advantage_flips": 0, "unresolved": 0,
              "same_model_pairs": [], "rows": []}
    for index, row in enumerate(rows):
        report["row_count"] += 1
        row_id = row.get("id", index) if isinstance(row, dict) else index
        if not isinstance(row, dict) or "rollouts" in row or "samples" in row:
            scored = _rollouts(row)
            flipped = _advantage_flip(scored)
            models = [sample.get("model") for sample, _ in scored]
            report["advantage_flips"] += flipped
            correct = [value for _, value in scored]
            unresolved = any(_is_mismatch(sample) and value is None
                             for sample, value in scored)
            if isinstance(row, dict) and _is_mismatch(row):
                unresolved |= not correct or None in correct
        elif any(key in row for key in ("chosen", "chosen_answer", "rejected", "rejected_answer")):
            correct = list(_preference(row))
            models = [row.get(f"{side}_model") or (
                row[side].get("model") if isinstance(row.get(side), dict) else None
            ) for side in ("chosen", "rejected")]
            flipped = correct[0] is False or correct[1] is True
            unresolved = _is_mismatch(row) and None in correct
        else:
            value = _correctness(row, row.get("reference_answer", row.get("ground_truth")))
            correct = [value]
            old = row.get("reward", row.get("score", 0 if _is_mismatch(row) else None))
            models = []
            flipped = value is not None and old in (0, 1) and value != old
            unresolved = _is_mismatch(row) and value is None
        same_model = len(models) == 2 and bool(models[0]) and models[0] == models[1]
        if same_model:
            report["same_model_pairs"].append(row_id)
        report["flips"] += flipped
        report["unresolved"] += unresolved
        report["rows"].append({"id": row_id, "correct": correct, "flipped": flipped,
                               "same_model": same_model, "unresolved": unresolved})
    return report
