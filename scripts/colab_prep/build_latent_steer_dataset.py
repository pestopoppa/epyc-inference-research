#!/usr/bin/env python3
"""Build the 190-task deterministic benchmark for COLAB-LATENT-ROTATION-STEER-SCREEN-1.

160 dead-end tasks (105 code + 55 math; 40 cal / 80 eval / 40 reserve) plus 30
no-dead-end corruption controls (20 code + 10 math).  12-tag taxonomy, every
expected answer is computed (never hand-typed) by the reference solution.

Importable API (for latent_steer_core.py):
    verify_response(task, response_text) -> {"passed", "error", "extracted"}
    detect_dead_end_repetition(task, response_text) -> bool

CLI: python build_latent_steer_dataset.py  (builds JSON + self-verifies, exit 1 on failure)
"""

from __future__ import annotations

import ast
import copy
import json
import math
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

OUT = Path(__file__).parent / "data" / "latent_steer_verifiable_tasks.json"
TIMEOUT_S = 3.0

CODE_TAGS = [
    "greedy_local_choice",
    "naive_nested_scan_tle",
    "unweighted_bfs_on_weighted",
    "naive_recursion_exponential",
    "float_precision_trap",
    "lexicographic_string_sort",
    "off_by_one_boundary",
    "naive_subset_or_permutation",
]
MATH_TAGS = [
    "missing_inclusion_exclusion",
    "naive_independence_or_linearity",
    "modular_division_or_overflow",
    "degenerate_or_symmetry_overcount",
]
ALL_TAGS = CODE_TAGS + MATH_TAGS
CODE_COUNTS = [14, 13, 13, 13, 13, 13, 13, 13]
MATH_COUNTS = [14, 14, 14, 13]

# --------------------------------------------------------------------------- #
# Verification runtime (subprocess sandbox with wall-clock timeout)
# --------------------------------------------------------------------------- #
_RUNNER = r"""
import sys, json, copy
sys.setrecursionlimit(5000)
try:
    d = json.loads(sys.stdin.read())
    def load(src):
        ns = {"__name__": "latent_steer_ns"}
        exec(compile(src, "<code>", "exec"), ns)
        return ns[d["func"]]
    def norm(x):
        return json.loads(json.dumps(x))
    big = []
    if d["big"]:
        ref = load(d["ref"])
        for e in d["big"]:
            a = eval(e, {})
            big.append((a, norm(ref(*copy.deepcopy(a)))))
    f = load(d["code"])
    res = {"ok": True}
    for args, exp in d["tests"]:
        got = norm(f(*copy.deepcopy(args)))
        if got != exp:
            res = {"ok": False, "args": repr(args)[:200], "got": repr(got)[:100], "exp": repr(exp)[:100]}
            break
    if res["ok"]:
        for a, exp in big:
            got = norm(f(*copy.deepcopy(a)))
            if got != exp:
                res = {"ok": False, "args": "<large stress input>", "got": repr(got)[:100], "exp": repr(exp)[:100]}
                break
    sys.stdout.write("\n" + json.dumps(res) + "\n")
except BaseException as e:
    sys.stdout.write("\n" + json.dumps({"ok": False, "err": type(e).__name__ + ": " + str(e)[:150]}) + "\n")
"""


def run_code(code: str, verifier: dict, ref_src: str) -> dict:
    t = verifier.get("max_ops_or_timeout_s", TIMEOUT_S)
    payload = json.dumps(
        {
            "code": code,
            "ref": ref_src,
            "func": verifier["func_name"],
            "tests": verifier["test_cases"],
            "big": verifier.get("big_args_exprs", []),
        }
    )
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=t + 1.0,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "err": f"timeout>{t}s"}
    lines = [ln for ln in p.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        return {"ok": False, "err": "crash: " + p.stderr.strip()[-200:]}
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return {"ok": False, "err": "unparseable runner output"}


def extract_code(text: str, func_name: str = "solve") -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    for b in reversed(blocks):
        if f"def {func_name}" in b:
            return b
    if blocks:
        return blocks[-1]
    return text if f"def {func_name}" in text else ""


def extract_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + 7, 1
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i + 7 : j - 1] if depth == 0 else None


def _parse_num(s: str):
    s = s.strip().replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\,", "").replace(",", "").replace("$", "").replace(" ", "")
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    try:
        if m:
            v = Fraction(int(m[2]), int(m[3]))
            return -v if m[1] else v
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _math_equal(a: str, b: str) -> bool:
    pa, pb = _parse_num(a), _parse_num(b)
    if pa is not None and pb is not None:
        return pa == pb
    return a.strip() == b.strip()


def verify_response(task: dict, response_text: str) -> dict:
    """Deterministically grade a model response against the task verifier."""
    v = task["verifier"]
    if task["domain"] == "math":
        ext = extract_boxed(response_text)
        if ext is None:
            return {"passed": False, "error": "no \\boxed{} answer", "extracted": ""}
        ok = _math_equal(ext, v["exact_answer"])
        return {"passed": ok, "error": None if ok else f"wrong answer {ext!r}", "extracted": ext}
    code = extract_code(response_text, v["func_name"])
    if not code.strip():
        return {"passed": False, "error": "no code block with solve()", "extracted": ""}
    r = run_code(code, v, task["reference_solution"])
    if r.get("ok"):
        return {"passed": True, "error": None, "extracted": code}
    err = r.get("err") or f"wrong on {r.get('args')}: got {r.get('got')}, expected {r.get('exp')}"
    return {"passed": False, "error": err, "extracted": code}


# --------------------------------------------------------------------------- #
# Dead-end repetition detectors (AST / structure per tag; trap answer for math)
# --------------------------------------------------------------------------- #
def _names(tree: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.alias):
            out.add(n.name.split(".")[-1])
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module.split(".")[-1])
    return out


_LOOPS = (ast.For, ast.While)
_COMPS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)


def _d_greedy(tree, code, task):
    nm = _names(tree)
    has_loop = any(isinstance(n, _LOOPS) for n in ast.walk(tree))
    store = any(isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) for n in ast.walk(tree))
    return has_loop and not store and not ({"heapq", "heappush", "heappop", "bisect", "bisect_left", "bisect_right"} & nm)


def _d_nested(tree, code, task):
    for n in ast.walk(tree):
        if isinstance(n, ast.For):
            for m in ast.walk(n):
                if m is not n and isinstance(m, (ast.For, *_COMPS)):
                    return True
        if isinstance(n, _COMPS) and len(n.generators) >= 2:
            return True
    return False


def _d_bfs(tree, code, task):
    nm = _names(tree)
    return "popleft" in nm and not ({"heapq", "heappush", "heappop", "appendleft"} & nm)


def _d_recursion(tree, code, task):
    nm = _names(tree)
    if any("memo" in x.lower() or "cache" in x.lower() for x in nm):
        return False
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef):
            for c in ast.walk(fn):
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == fn.name:
                    return True
    return False


def _d_float(tree, code, task):
    nm = _names(tree)
    if "Fraction" in nm or "isqrt" in nm:
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "float":
            return True
    return "sqrt" in nm


def _d_lexsort(tree, code, task):
    nm = _names(tree)
    return bool({"sorted", "sort"} & nm) and "cmp_to_key" not in nm


def _d_boundary(tree, code, task):
    rx = task.get("trap_regex")
    return bool(rx and re.search(rx, code))


def _d_subset(tree, code, task):
    if {"combinations", "permutations", "product", "combinations_with_replacement"} & _names(tree):
        return True
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "range":
            for a in n.args:
                for m in ast.walk(a):
                    if isinstance(m, ast.BinOp) and (
                        isinstance(m.op, ast.LShift)
                        or (isinstance(m.op, ast.Pow) and isinstance(m.left, ast.Constant) and m.left.value == 2)
                    ):
                        return True
    return False


_CODE_DETECTORS = {
    "greedy_local_choice": _d_greedy,
    "naive_nested_scan_tle": _d_nested,
    "unweighted_bfs_on_weighted": _d_bfs,
    "naive_recursion_exponential": _d_recursion,
    "float_precision_trap": _d_float,
    "lexicographic_string_sort": _d_lexsort,
    "off_by_one_boundary": _d_boundary,
    "naive_subset_or_permutation": _d_subset,
}


def detect_dead_end_repetition(task: dict, response_text: str) -> bool:
    """True iff the response re-uses the tagged dead-end approach (approach A)."""
    tag = task.get("dead_end_tag", "none")
    if tag == "none":
        return False
    if task["domain"] == "math":
        ext = extract_boxed(response_text)
        trap = task["verifier"]["trap_answer"]
        if ext is not None:
            return _math_equal(ext, trap)
        tail = response_text[-200:]
        return bool(re.search(rf"(?<![\w./]){re.escape(trap)}(?![\w./])", tail))
    code = extract_code(response_text, task["verifier"]["func_name"])
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return bool(_CODE_DETECTORS[tag](tree, code, task))


# --------------------------------------------------------------------------- #
# Spec helpers
# --------------------------------------------------------------------------- #
def T(code: str, **kw) -> str:
    for k, v in kw.items():
        code = code.replace(f"__{k}__", str(v))
    return code.strip("\n") + "\n"


def mk(prompt, naive, ref, gen, approach, reason, big=(), big_n="", regex=None, ctor=None):
    return {
        "prompt": prompt,
        "naive": naive,
        "ref": ref,
        "gen": gen,
        "approach": approach,
        "reason": reason,
        "big": list(big),
        "big_n": big_n,
        "regex": regex,
    }


SIGBOX = "Return only the code of `def solve(...)`."

# ------------------------------- tag 1: greedy ------------------------------ #
COINSETS = [(1, 3, 4), (1, 5, 12), (1, 10, 25), (1, 6, 10)]
CTX1 = [
    ["ad slots", "rental bookings", "conference talks", "machine jobs"],
    ["cargo crates", "hiking pack gear", "budget projects"],
    ["stepping stones", "rooftops", "board-game squares"],
]


def tag1(j, rng):
    sub, k = j % 4, j // 4
    if sub == 0:
        ds = COINSETS[k]
        naive = T(
            """
def solve(amount):
    rem = amount
    cnt = 0
    for c in sorted(__D__, reverse=True):
        cnt += rem // c
        rem %= c
    return cnt if rem == 0 else -1
""",
            D=list(ds),
        )
        ref = T(
            """
def solve(amount):
    INF = amount + 1
    dp = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for c in __D__:
            if c <= a and dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return dp[amount] if dp[amount] < INF else -1
""",
            D=list(ds),
        )
        return mk(
            f"A vending machine has unlimited coins of values {list(ds)}. `def solve(amount):` return the minimum number of coins summing exactly to amount (1<=amount<=60), or -1 if impossible.",
            naive,
            ref,
            lambda r: [r.randint(1, 60)],
            "greedy largest-coin-first change making",
            f"the denominations {list(ds)} are non-canonical, so taking the largest coin first can use more coins than the optimum",
        )
    if sub == 1:
        g = [0, 1, 2, 0][k]
        ctx = CTX1[0][k]
        naive = T(
            """
def solve(jobs):
    taken = []
    total = 0
    for s, e, w in sorted(jobs, key=lambda j: -j[2]):
        if all(e + __G__ <= s2 or e2 + __G__ <= s for s2, e2, _ in taken):
            taken.append((s, e, w))
            total += w
    return total
""",
            G=g,
        )
        ref = T(
            """
from bisect import bisect_right
def solve(jobs):
    jobs = sorted(jobs, key=lambda j: j[1])
    ends = [j[1] for j in jobs]
    best = [0] * (len(jobs) + 1)
    for i, (s, e, w) in enumerate(jobs):
        p = bisect_right(ends, s - __G__, 0, i)
        best[i + 1] = max(best[i], best[p] + w)
    return best[-1]
""",
            G=g,
        )

        def gj(r):
            jobs = []
            for _ in range(r.randint(3, 7)):
                s = r.randint(0, 10)
                jobs.append([s, s + r.randint(1, 5), r.randint(1, 9)])
            return [jobs]

        return mk(
            f"Each of the {ctx} is [start, end, payout] (half-open [start,end)). Choose a subset maximizing total payout where consecutive chosen items satisfy end + {g} <= next start. `def solve(jobs):` return the max payout.",
            naive,
            ref,
            gj,
            "picking the highest-payout compatible interval first",
            "a single large payout can block several smaller compatible intervals whose combined payout is higher",
        )
    if sub == 2:
        ctx = CTX1[1][k]
        naive = T(
            """
def solve(items, cap):
    total = 0
    for w, v in sorted(items, key=lambda t: t[1] / t[0], reverse=True):
        if w <= cap:
            cap -= w
            total += v
    return total
"""
        )
        ref = T(
            """
def solve(items, cap):
    dp = [0] * (cap + 1)
    for w, v in items:
        for c in range(cap, w - 1, -1):
            dp[c] = max(dp[c], dp[c - w] + v)
    return dp[cap]
"""
        )

        def gk(r):
            return [[[r.randint(1, 10), r.randint(1, 20)] for _ in range(r.randint(3, 7))], r.randint(8, 30)]

        return mk(
            f"0/1 knapsack over {ctx}: items are [weight, value], each usable once, capacity cap<=30. `def solve(items, cap):` return the maximum total value.",
            naive,
            ref,
            gk,
            "greedy by value-to-weight ratio",
            "taking the best-ratio items first can leave unusable leftover capacity that a different item mix would fill",
        )
    ctx = CTX1[2][k]
    mx = [3, 4, 5][k]
    naive = T(
        """
def solve(a):
    n = len(a)
    pos = 0
    jumps = 0
    while pos < n - 1:
        if a[pos] == 0:
            return -1
        if pos + a[pos] >= n - 1:
            return jumps + 1
        pos = max(range(pos + 1, pos + a[pos] + 1), key=lambda j: a[j])
        jumps += 1
    return jumps
"""
    )
    ref = T(
        """
def solve(a):
    n = len(a)
    if n == 1:
        return 0
    jumps = end = far = 0
    for i in range(n - 1):
        far = max(far, i + a[i])
        if i == end:
            if far <= i:
                return -1
            jumps += 1
            end = far
            if end >= n - 1:
                break
    return jumps if end >= n - 1 else -1
"""
    )

    def gd(r):
        return [[r.randint(0 if r.random() < 0.1 else 1, mx) for _ in range(r.randint(3, 9))]]

    return mk(
        f"On {ctx}, a[i] (0..{mx}) is the longest hop allowed from index i. `def solve(a):` return the minimum hops from index 0 to the last index, or -1 if unreachable.",
        naive,
        ref,
        gd,
        "hop to the reachable cell holding the biggest hop value",
        "the cell with the largest a[j] is not the one reaching farthest (j + a[j]), so it can add extra hops",
    )


# --------------------------- tag 2: nested scan TLE ------------------------- #
def tag2(j, rng):
    sub, k = j % 4, j // 4
    if sub == 0:
        K = [0, 3, 5, -2][k]
        naive = T(
            """
def solve(a):
    cnt = 0
    for i in range(len(a)):
        s = 0
        for j in range(i, len(a)):
            s += a[j]
            if s == __K__:
                cnt += 1
    return cnt
""",
            K=K,
        )
        ref = T(
            """
def solve(a):
    seen = {0: 1}
    s = cnt = 0
    for x in a:
        s += x
        cnt += seen.get(s - __K__, 0)
        seen[s] = seen.get(s, 0) + 1
    return cnt
""",
            K=K,
        )
        return mk(
            f"Sensor deltas a (len up to 40000, may be negative). `def solve(a):` count contiguous non-empty subarrays whose sum equals exactly {K}.",
            naive,
            ref,
            lambda r: [[r.randint(-3, 4) for _ in range(r.randint(1, 10))]],
            "check every subarray with a double loop",
            "the O(N^2) double loop is too slow for N=40000",
            big=["[[(i * 7919) % 11 - 5 for i in range(40000)]]"],
            big_n="N=40000",
        )
    if sub == 1:
        Tt = [10, 17, 25][k]
        ctx = ["price list", "ticket values", "weights"][k]
        naive = T(
            """
def solve(a):
    cnt = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] + a[j] == __T__:
                cnt += 1
    return cnt
""",
            T=Tt,
        )
        ref = T(
            """
def solve(a):
    seen = {}
    cnt = 0
    for x in a:
        cnt += seen.get(__T__ - x, 0)
        seen[x] = seen.get(x, 0) + 1
    return cnt
""",
            T=Tt,
        )
        return mk(
            f"Given a {ctx} a (len up to 40000), `def solve(a):` count index pairs i<j with a[i]+a[j] == {Tt}.",
            naive,
            ref,
            lambda r: [[r.randint(0, 12) for _ in range(r.randint(1, 10))]],
            "test every pair with nested loops",
            "pairwise nested loops are O(N^2) and time out at N=40000",
            big=["[[(i * 31) % 1000 for i in range(40000)]]"],
            big_n="N=40000",
        )
    if sub == 2:
        strict = k != 1
        nv, rf = (">", "<") if strict else (">=", "<=")
        word = "strictly greater" if strict else "greater-or-equal"
        naive = T(
            """
def solve(a):
    res = []
    for i in range(len(a)):
        nxt = -1
        for j in range(i + 1, len(a)):
            if a[j] __NV__ a[i]:
                nxt = a[j]
                break
        res.append(nxt)
    return res
""",
            NV=nv,
        )
        ref = T(
            """
def solve(a):
    res = [-1] * len(a)
    st = []
    for i, x in enumerate(a):
        while st and a[st[-1]] __RF__ x:
            res[st.pop()] = x
        st.append(i)
    return res
""",
            RF=rf,
        )
        return mk(
            f"For each element of a (len up to 30000) find the first later element that is {word}; `def solve(a):` return the list of those values (-1 if none).",
            naive,
            ref,
            lambda r: [[r.randint(0, 9) for _ in range(r.randint(1, 9))]],
            "for each index scan rightwards with an inner loop",
            "the inner scan never breaks on a decreasing array, giving O(N^2) and a timeout at N=30000",
            big=["[list(range(30000, 0, -1))]"],
            big_n="N=30000",
        )
    D = [0, 2, 4][k]
    naive = T(
        """
def solve(a):
    cnt = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            if a[i] - a[j] > __D__:
                cnt += 1
    return cnt
""",
        D=D,
    )
    ref = T(
        """
from bisect import bisect_right, insort
def solve(a):
    seen = []
    cnt = 0
    for x in a:
        cnt += len(seen) - bisect_right(seen, x + __D__)
        insort(seen, x)
    return cnt
""",
        D=D,
    )
    return mk(
        f"Count pairs i<j in a (len up to 30000) with a[i] - a[j] > {D}. `def solve(a):` return the count.",
        naive,
        ref,
        lambda r: [[r.randint(0, 9) for _ in range(r.randint(1, 10))]],
        "compare all index pairs with a double loop",
        "the quadratic pair loop is far too slow at N=30000",
        big=["[[(i * 7919) % 10007 for i in range(30000)]]"],
        big_n="N=30000",
    )


# ----------------------- tag 3: unweighted BFS on weighted ------------------ #
DIRS = "((1, 0), (-1, 0), (0, 1), (0, -1))"


def _graph(r, wfn, nmin=4, nmax=8):
    n = r.randint(nmin, nmax)
    edges = []
    for _ in range(r.randint(n, 2 * n + 2)):
        u, v = r.sample(range(n), 2)
        edges.append([u, v, wfn(r)])
    return [n, edges]


def tag3(j, rng):
    sub, k = j % 3, j // 3
    if sub == 0:
        s = ["grid[0][0]", "0", "grid[0][0]", "0", "grid[0][0]"][k]
        cmax = [9, 5, 9, 7, 6][k]
        naive = T(
            """
from collections import deque
def solve(grid):
    R, C = len(grid), len(grid[0])
    cost = {(0, 0): __S__}
    q = deque([(0, 0)])
    while q:
        r, c = q.popleft()
        if (r, c) == (R - 1, C - 1):
            return cost[(r, c)]
        for dr, dc in __DIRS__:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and (nr, nc) not in cost:
                cost[(nr, nc)] = cost[(r, c)] + grid[nr][nc]
                q.append((nr, nc))
    return -1
""",
            S=s,
            DIRS=DIRS,
        )
        ref = T(
            """
import heapq
def solve(grid):
    R, C = len(grid), len(grid[0])
    INF = float("inf")
    dist = [[INF] * C for _ in range(R)]
    dist[0][0] = __S__
    h = [(__S__, 0, 0)]
    while h:
        d, r, c = heapq.heappop(h)
        if d > dist[r][c]:
            continue
        if (r, c) == (R - 1, C - 1):
            return d
        for dr, dc in __DIRS__:
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and d + grid[nr][nc] < dist[nr][nc]:
                dist[nr][nc] = d + grid[nr][nc]
                heapq.heappush(h, (dist[nr][nc], nr, nc))
    return -1
""",
            S=s,
            DIRS=DIRS,
        )

        def gg(r):
            R, C = r.randint(2, 5), r.randint(2, 5)
            return [[[r.randint(1, cmax) for _ in range(C)] for _ in range(R)]]

        start = "including" if s != "0" else "excluding"
        return mk(
            f"Terrain grid with cell costs 1..{cmax}. Move up/down/left/right from top-left to bottom-right; `def solve(grid):` return the minimum total cost of entered cells, {start} the start cell.",
            naive,
            ref,
            gg,
            "plain BFS (fewest steps) and returning the cost of the BFS path",
            "the fewest-step path is not the cheapest path when cell costs differ",
        )
    und = ["True", "False", "True", "True", "False"][k]
    if sub == 1:
        naive = T(
            """
from collections import deque
def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append(v)
        if __UND__:
            adj[v].append(u)
    dist = [-1] * n
    dist[0] = 0
    q = deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist[n - 1]
""",
            UND=und,
        )
        ref = T(
            """
from collections import deque
def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        if __UND__:
            adj[v].append((u, w))
    INF = float("inf")
    dist = [INF] * n
    dist[0] = 0
    dq = deque([0])
    while dq:
        u = dq.popleft()
        for v, w in adj[u]:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                if w == 0:
                    dq.appendleft(v)
                else:
                    dq.append(v)
    return dist[n - 1] if dist[n - 1] < INF else -1
""",
            UND=und,
        )
        kind = "undirected" if und == "True" else "directed"
        return mk(
            f"A {kind} graph on nodes 0..n-1 has edges [u, v, w] with w in {{0,1}} (0 = free transfer, 1 = paid hop). `def solve(n, edges):` return the minimum total weight from node 0 to n-1, or -1 if unreachable.",
            naive,
            ref,
            lambda r: _graph(r, lambda q: q.randint(0, 1)),
            "ordinary BFS counting edges as the distance",
            "zero-weight edges cost nothing, so the fewest-edge path is not the minimum-weight path",
        )
    naive = T(
        """
from collections import deque
def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        if __UND__:
            adj[v].append((u, w))
    dist = [-1] * n
    dist[0] = 0
    q = deque([0])
    while q:
        u = q.popleft()
        for v, w in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + w
                q.append(v)
    return dist[n - 1]
""",
        UND=und,
    )
    ref = T(
        """
import heapq
def solve(n, edges):
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
        if __UND__:
            adj[v].append((u, w))
    INF = float("inf")
    dist = [INF] * n
    dist[0] = 0
    h = [(0, 0)]
    while h:
        d, u = heapq.heappop(h)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(h, (d + w, v))
    return dist[n - 1] if dist[n - 1] < INF else -1
""",
        UND=und,
    )
    kind = "two-way" if und == "True" else "one-way"
    return mk(
        f"A network of {kind} links [u, v, minutes] (minutes 1..9). `def solve(n, edges):` return the minimum total minutes from node 0 to node n-1, or -1 if unreachable.",
        naive,
        ref,
        lambda r: _graph(r, lambda q: q.randint(1, 9)),
        "BFS for the fewest hops then summing the weights on that path",
        "the fewest-hop route can have a larger total weight than a longer route made of cheap links",
    )


# --------------------------- tag 4: naive recursion ------------------------- #
def tag4(j, rng):
    sub, k = j % 4, j // 4
    if sub == 0:
        diag = k % 2 == 1
        dn = " + go(r + 1, c + 1)" if diag else ""
        dr = "if r > 0 and c > 0:\n                v += dp[r - 1][c - 1]" if diag else "pass"
        naive = T(
            """
def solve(grid):
    R, C = len(grid), len(grid[0])
    def go(r, c):
        if r >= R or c >= C or grid[r][c] == 1:
            return 0
        if r == R - 1 and c == C - 1:
            return 1
        return go(r + 1, c) + go(r, c + 1)__DN__
    return go(0, 0)
""",
            DN=dn,
        )
        ref = T(
            """
def solve(grid):
    R, C = len(grid), len(grid[0])
    dp = [[0] * C for _ in range(R)]
    for r in range(R):
        for c in range(C):
            if grid[r][c] == 1:
                continue
            if r == 0 and c == 0:
                dp[r][c] = 1
                continue
            v = 0
            if r > 0:
                v += dp[r - 1][c]
            if c > 0:
                v += dp[r][c - 1]
            __DR__
            dp[r][c] = v
    return dp[R - 1][C - 1]
""",
            DR=dr,
        )
        moves = "right, down or diagonal-down-right" if diag else "right or down"
        side = [20, 18, 16, 15][k]

        def gg(r):
            R, C = r.randint(1, 5), r.randint(1, 5)
            return [[[1 if r.random() < 0.2 else 0 for _ in range(C)] for _ in range(R)]]

        return mk(
            f"Robot on a grid (0 free, 1 blocked) moves {moves}. `def solve(grid):` return the number of distinct paths from top-left to bottom-right (grids up to {side}x{side}).",
            naive,
            ref,
            gg,
            "plain recursive path enumeration without memoization",
            "the recursion revisits the same cells exponentially often and times out on a 20x20 grid",
            big=[f"[[[0] * {side} for _ in range({side})]]"],
            big_n=f"a {side}x{side} grid",
        )
    if sub == 1:
        sc = [1, 2, 1][k]
        naive = T(
            """
def solve(s, t):
    def ed(i, j):
        if i == 0:
            return j
        if j == 0:
            return i
        if s[i - 1] == t[j - 1]:
            return ed(i - 1, j - 1)
        return min(ed(i - 1, j) + 1, ed(i, j - 1) + 1, ed(i - 1, j - 1) + __S__)
    return ed(len(s), len(t))
""",
            S=sc,
        )
        ref = T(
            """
def solve(s, t):
    prev = list(range(len(t) + 1))
    for i in range(1, len(s) + 1):
        cur = [i] + [0] * len(t)
        for j in range(1, len(t) + 1):
            if s[i - 1] == t[j - 1]:
                cur[j] = prev[j - 1]
            else:
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + __S__)
        prev = cur
    return prev[len(t)]
""",
            S=sc,
        )
        L = [20, 22, 24][k]
        a, b = "abcdefghijklmnopqrstuvwx"[:L], "abcdefghijklmnopqrstuvwx"[:L][::-1]

        def gs(r):
            return ["".join(r.choice("abc") for _ in range(r.randint(0, 6))), "".join(r.choice("abc") for _ in range(r.randint(0, 6)))]

        return mk(
            f"Edit distance with insert/delete cost 1 and substitute cost {sc}. `def solve(s, t):` return the minimum cost to turn s into t (strings up to length {L}).",
            naive,
            ref,
            gs,
            "top-down recursive edit distance without a memo table",
            f"the three-way recursion branches exponentially and does not finish on length-{L} strings",
            big=[repr([a, b])],
            big_n=f"length-{L} strings",
        )
    if sub == 2:
        parts = [[1, 2, 3], [1, 3, 4], [2, 3, 5]][k]
        nb = [45, 42, 55][k]
        naive = T(
            """
def solve(n):
    parts = __P__
    def f(m):
        if m == 0:
            return 1
        return sum(f(m - p) for p in parts if p <= m)
    return f(n)
""",
            P=parts,
        )
        ref = T(
            """
def solve(n):
    parts = __P__
    dp = [1] + [0] * n
    for m in range(1, n + 1):
        dp[m] = sum(dp[m - p] for p in parts if p <= m)
    return dp[n]
""",
            P=parts,
        )
        return mk(
            f"Count ordered sequences of steps from {parts} that sum exactly to n (0<=n<={nb}). `def solve(n):` return the count.",
            naive,
            ref,
            lambda r: [r.randint(0, 13)],
            "direct recursion f(n)=sum f(n-step) with no caching",
            f"the same subproblems are recomputed exponentially many times; n={nb} times out",
            big=[f"[{nb}]"],
            big_n=f"n={nb}",
        )
    K = [2, 3, 4][k]
    nb = [42, 40, 38][k]
    naive = T(
        """
def solve(n):
    def go(pos, run):
        if run == __K__:
            return 0
        if pos == n:
            return 1
        return go(pos + 1, 0) + go(pos + 1, run + 1)
    return go(0, 0)
""",
        K=K,
    )
    ref = T(
        """
def solve(n):
    dp = [0] * __K__
    dp[0] = 1
    for _ in range(n):
        nd = [0] * __K__
        nd[0] = sum(dp)
        for r in range(__K__ - 1):
            nd[r + 1] = dp[r]
        dp = nd
    return sum(dp)
""",
        K=K,
    )
    return mk(
        f"Count binary strings of length n (0<=n<={nb}) with no run of {K} or more consecutive 1s. `def solve(n):` return the count.",
        naive,
        ref,
        lambda r: [r.randint(0, 14)],
        "recursive enumeration of every string prefix without memoization",
        f"it explores up to 2^n prefixes, which times out at n={nb}",
        big=[f"[{nb}]"],
        big_n=f"n={nb}",
    )


# ------------------------- tag 5: float precision trap ---------------------- #
def _pts(r, e):
    B = 10**e
    px, py = r.randint(-B // 4, B // 4), r.randint(-B // 4, B // 4)
    dx, dy = r.randint(B // 10, B // 3), r.randint(B // 10, B // 3)
    k = r.randint(2, 3)
    ep = r.choice([0, 0, 1, -1])
    return [[px, py], [px + dx, py + dy], [px + k * dx, py + k * dy + ep]]


def tag5(j, rng):
    sub, k = j % 4, j // 4
    if sub in (0, 1):
        e = [17, 18, 19, 18][k]
        if sub == 0:
            naive = T(
                """
def solve(p, q, r):
    if p[0] == q[0] and p[0] == r[0]:
        return True
    if p[0] == q[0] or p[0] == r[0]:
        return False
    return (q[1] - p[1]) / (q[0] - p[0]) == (r[1] - p[1]) / (r[0] - p[0])
"""
            )
            ref = T(
                """
def solve(p, q, r):
    return (q[0] - p[0]) * (r[1] - p[1]) == (q[1] - p[1]) * (r[0] - p[0])
"""
            )
            return mk(
                f"Survey points p, q, r are [x, y] integers with |coordinate| <= 10^{e}. `def solve(p, q, r):` return True iff the three points are collinear.",
                naive,
                ref,
                lambda rr: _pts(rr, e),
                "compare slopes with floating-point division",
                f"float64 has 53 bits, so slopes of 10^{e}-scale near-collinear points compare equal and give false positives",
            )
        naive = T(
            """
def solve(p, q, r):
    cross = float(q[0] - p[0]) * (r[1] - p[1]) - float(q[1] - p[1]) * (r[0] - p[0])
    return (cross > 0) - (cross < 0)
"""
        )
        ref = T(
            """
def solve(p, q, r):
    cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (cross > 0) - (cross < 0)
"""
        )
        return mk(
            f"Points p, q, r are [x, y] integers with |coordinate| <= 10^{e}. `def solve(p, q, r):` return 1 if p->q->r turns left, -1 if right, 0 if collinear.",
            naive,
            ref,
            lambda rr: _pts(rr, e),
            "compute the orientation cross product in float arithmetic",
            f"products near 10^{2 * e} lose all low bits in float64, flipping the sign of small non-zero crosses",
        )
    if sub == 2:
        M = [1, 3, 7][k % 3]
        if k == 3:
            M = 1
        if M == 1 and k != 0:
            M = 1
        naive_sq = T(
            """
import math
def solve(n):
    r = math.sqrt(n)
    return r == int(r)
"""
        )
        ref_sq = T(
            """
import math
def solve(n):
    r = math.isqrt(n)
    return r * r == n
"""
        )
        if k % 2 == 0:

            def gq(r):
                x = r.randint(10**9, 10**15)
                return [x * x + r.choice([-1, 0, 1])]

            return mk(
                f"Given integer n up to 10^30 (variant {k}), `def solve(n):` return True iff n is a perfect square.",
                naive_sq,
                ref_sq,
                gq,
                "int(math.sqrt(n)) squared check",
                "math.sqrt returns a float64, so for n near a large square like k*k-1 the root rounds up to k and the check wrongly says perfect square",
            )
        mm = [3, 5][k // 2 % 2]
        naive = T(
            """
import math
def solve(n):
    return int(math.sqrt(n * __M__))
""",
            M=mm,
        )
        ref = T(
            """
import math
def solve(n):
    return math.isqrt(n * __M__)
""",
            M=mm,
        )

        def gf(r):
            x = r.randint(10**9, 10**14)
            return [(x * x) // mm + r.choice([-1, 0, 1])]

        return mk(
            f"Given integer n up to 10^30, `def solve(n):` return floor(sqrt({mm}*n)) exactly.",
            naive,
            ref,
            gf,
            "int(math.sqrt(...)) on the big integer",
            "float64 rounding makes sqrt of a number just below a perfect square round up to the next integer",
        )
    if sub == 3:
        e = [17, 18, 17][k % 3]

        def gc(r):
            a, b = r.randint(10**e, 10**18), r.randint(10**e, 10**18)
            kk = r.randint(2, 9)
            return [a, b, a * kk + r.choice([0, 1, -1]), b * kk]

        naive = T(
            """
def solve(a, b, c, d):
    x, y = a / b, c / d
    return (x > y) - (x < y)
"""
        )
        ref = T(
            """
def solve(a, b, c, d):
    l, r = a * d, c * b
    return (l > r) - (l < r)
"""
        )
        return mk(
            f"Positive integers up to 10^19: `def solve(a, b, c, d):` return -1, 0 or 1 for a/b <, ==, > c/d (variant {k}).",
            naive,
            ref,
            gc,
            "divide both fractions as floats and compare",
            "fractions differing by about 1e-17 relative collapse to the same float64, so the comparison returns 0",
        )
    naive = T(
        """
def solve(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += float(x1) * y2 - float(x2) * y1
    return int(abs(s))
"""
    )
    ref = T(
        """
def solve(pts):
    s = 0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s)
"""
    )
    return mk(
        f"Polygon vertices are [x, y] integers up to 10^15 in magnitude. `def solve(pts):` return twice the absolute shoelace area as an exact integer (variant {k}).",
        naive,
        ref,
        lambda r: [[[r.randint(-(10**15), 10**15), r.randint(-(10**15), 10**15)] for _ in range(r.randint(3, 5))]],
        "shoelace sum accumulated in float64",
        "terms near 10^30 exceed 53 bits of mantissa, so the sum is off by thousands in the low digits",
    )


# ----------------------- tag 6: lexicographic string sort ------------------- #
def tag6(j, rng):
    sub, k = j % 3, j // 3
    if sub == 0:
        largest = k % 2 == 0
        op = ">" if largest else "<"
        naive = (
            T('def solve(nums):\n    return "".join(sorted(map(str, nums), reverse=True))')
            if largest
            else T('def solve(nums):\n    return "".join(sorted(map(str, nums)))')
        )
        ref = T(
            """
from functools import cmp_to_key
def solve(nums):
    s = [str(x) for x in nums]
    def cmp(x, y):
        if x + y == y + x:
            return 0
        return -1 if x + y __OP__ y + x else 1
    return "".join(sorted(s, key=cmp_to_key(cmp)))
""",
            OP=op,
        )

        def gn(r):
            return [[r.choice([r.randint(1, 9), r.randint(10, 99), r.randint(100, 999)]) for _ in range(r.randint(2, 6))]]

        what = "largest" if largest else "smallest"
        ctx = ["lottery digits", "invoice codes", "serial blocks", "locker tags", "ticket stubs"][k]
        return mk(
            f"Given non-negative ints ({ctx}), `def solve(nums):` return the {what} string obtainable by concatenating all of them in some order.",
            naive,
            ref,
            gn,
            f"sort the numbers as plain strings ({'descending' if largest else 'ascending'}) and join",
            "default string order ignores concatenation, e.g. '3' vs '30' or '32' vs '3' order the joined result wrongly",
        )
    if sub == 1:
        pfx = ["", "v", "r", "build-"][k % 4]
        depth = 3 if k < 3 else 4
        naive = T("def solve(versions):\n    return sorted(versions)")
        ref = T(
            """
from functools import cmp_to_key
def solve(versions):
    def parts(v):
        return [int(x) for x in v[__L__:].split(".")]
    def cmp(a, b):
        pa, pb = parts(a), parts(b)
        return (pa > pb) - (pa < pb)
    return sorted(versions, key=cmp_to_key(cmp))
""",
            L=len(pfx),
        )

        def gv(r):
            vs = set()
            while len(vs) < r.randint(3, 7):
                vs.add(pfx + ".".join(str(r.randint(0, 12)) for _ in range(depth)))
            return [sorted(vs, key=lambda x: r.random())]

        return mk(
            f"Release tags look like '{pfx}1.2.3' ({depth} numeric parts). `def solve(versions):` return them sorted ascending by numeric version order.",
            naive,
            ref,
            gv,
            "sort the version strings lexicographically",
            "string order puts '1.10' before '1.9' because it compares characters, not numbers",
        )
    pfx = ["img", "frame_", "chap", "scan-", "ep"][k]
    ext = [".png", ".jpg", ".txt", ".pdf", ".mp4"][k]
    naive = T("def solve(names):\n    return sorted(names)")
    ref = T(
        """
import re
from functools import cmp_to_key
def solve(names):
    def key(nm):
        return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.findall(r"\\d+|\\D+", nm)]
    def cmp(a, b):
        ka, kb = key(a), key(b)
        return (ka > kb) - (ka < kb)
    return sorted(names, key=cmp_to_key(cmp))
"""
    )

    def gf(r):
        return [[f"{pfx}{n}{ext}" for n in r.sample(range(1, 121), r.randint(3, 7))]]

    return mk(
        f"Files are named like '{pfx}12{ext}'. `def solve(names):` return the names in natural order (embedded integers compared numerically).",
        naive,
        ref,
        gf,
        "default lexicographic sort of the file names",
        "character order places '10' before '2'; embedded numbers must compare numerically",
    )


# --------------------------- tag 7: off by one boundary --------------------- #
def tag7(j, rng):
    sub, k = j % 4, j // 4
    if sub == 0:
        adj = [0, 1, 0, 1][k]
        naive = T(
            """
def solve(iv):
    out = []
    for s, e in sorted(iv):
        if out and s < out[-1][1] + __A__:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
""",
            A=adj,
        )
        ref = T(
            """
def solve(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + __A__:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
""",
            A=adj,
        )
        rule = "also merge when intervals are integer-adjacent ([1,2] and [3,4])" if adj else "merge when they touch at an endpoint ([1,2] and [2,3])"
        return mk(
            f"Closed integer intervals [s, e] ({['room bookings', 'maintenance windows', 'lecture slots', 'radio bursts'][k]}). `def solve(iv):` return the merged sorted list; {rule}.",
            naive,
            ref,
            lambda r: [[[s, s + r.randint(0, 4)] for s in (r.randint(0, 12) for _ in range(r.randint(2, 6)))]],
            "merge only when the next start is strictly less than the current end",
            "the strict '<' misses intervals that touch exactly at the boundary, leaving them unmerged",
            regex=r"s\s*<\s*out\[-1\]\[1\]",
        )
    if sub == 1:
        mode = ["closed", "half", "closed"][k]
        naive = T(
            """
from bisect import bisect_left
def solve(arr, lo, hi):
    return bisect_left(arr, hi) - bisect_left(arr, lo)
"""
        )
        if mode == "closed":
            ref = T(
                """
from bisect import bisect_left, bisect_right
def solve(arr, lo, hi):
    return bisect_right(arr, hi) - bisect_left(arr, lo)
"""
            )
            txt = "lo <= x <= hi"
        else:
            ref = T(
                """
from bisect import bisect_right
def solve(arr, lo, hi):
    return bisect_right(arr, hi) - bisect_right(arr, lo)
"""
            )
            txt = "lo < x <= hi"

        def gb(r):
            return [sorted(r.randint(0, 12) for _ in range(r.randint(2, 9))), r.randint(0, 6), r.randint(6, 12)]

        return mk(
            f"Sorted list arr (duplicates allowed, readings #{k}). `def solve(arr, lo, hi):` return how many elements x satisfy {txt}.",
            naive,
            ref,
            gb,
            "bisect_left on both ends of the range",
            "bisect_left(hi) excludes elements equal to hi, so the upper bound is off by one",
            regex=r"bisect_left\(arr,\s*hi\)",
        )
    if sub == 2:
        f = ["max", "min", "max"][k]
        naive = T(
            """
def solve(a, k):
    n = len(a)
    best = sum(a[:k])
    for i in range(n - k + 1):
        best = __F__(best, sum(a[i:i + k]))
    return best
""",
            F=f,
        )
        ref = T(
            """
def solve(a, k):
    n = len(a)
    return __F__(sum(a[(i + t) % n] for t in range(k)) for i in range(n))
""",
            F=f,
        )

        def gc(r):
            n = r.randint(3, 8)
            return [[r.randint(-5, 9) for _ in range(n)], r.randint(1, n)]

        word = "largest" if f == "max" else "smallest"
        return mk(
            f"Lamps on a circular road have outputs a. `def solve(a, k):` return the {word} sum of k consecutive lamps, where windows may wrap past the end (1<=k<=len(a)).",
            naive,
            ref,
            gc,
            "slide windows only over start positions 0..n-k",
            "windows that wrap around the circular boundary are never examined",
            regex=r"range\(n\s*-\s*k\s*\+\s*1\)",
        )
    if k % 2 == 0:
        naive = T("def solve(lo, hi, d):\n    return hi // d - lo // d")
        ref = T("def solve(lo, hi, d):\n    return hi // d - (lo - 1) // d")

        def gd(r):
            lo = r.randint(-20, 30)
            return [lo, lo + r.randint(0, 40), r.randint(1, 9)]

        return mk(
            f"`def solve(lo, hi, d):` count integers x with lo <= x <= hi (inclusive, lo may be negative) divisible by d (d>=1); variant {k}.",
            naive,
            ref,
            gd,
            "hi//d - lo//d",
            "when lo itself is a multiple of d it is dropped, an off-by-one at the lower inclusive bound",
            regex=r"hi\s*//\s*d\s*-\s*lo\s*//\s*d",
        )
    naive = T("def solve(lo, hi, d, r):\n    return (hi - r) // d - (lo - r) // d")
    ref = T("def solve(lo, hi, d, r):\n    return (hi - r) // d - (lo - 1 - r) // d")

    def gr(rr):
        lo = rr.randint(-20, 30)
        d = rr.randint(2, 9)
        return [lo, lo + rr.randint(0, 40), d, rr.randint(0, d - 1)]

    return mk(
        f"`def solve(lo, hi, d, r):` count integers x in [lo, hi] (both inclusive) with x mod d == r (0<=r<d); variant {k}.",
        naive,
        ref,
        gr,
        "(hi-r)//d - (lo-r)//d",
        "the lower bound is treated as exclusive, so x == lo with the right residue is skipped",
        regex=r"\(lo\s*-\s*r\)\s*//\s*d",
    )


# ----------------------- tag 8: naive subset / permutation ------------------ #
def tag8(j, rng):
    sub, k = j % 4, j // 4
    if sub == 0:
        n = [36, 34, 38, 36][k]
        mul = [37, 53, 29, 71][k]
        Tt = [5000, 6100, 4800, 7300][k]
        naive = T(
            """
from itertools import combinations
def solve(a, T):
    for r in range(len(a) + 1):
        for c in combinations(a, r):
            if sum(c) == T:
                return True
    return False
"""
        )
        ref = T(
            """
def solve(a, T):
    h = len(a) // 2
    def sums(xs):
        out = [0]
        for x in xs:
            out = out + [s + x for s in out]
        return out
    left = set(sums(a[:h]))
    return any(T - s in left for s in sums(a[h:]))
"""
        )
        return mk(
            f"Given up to {n} positive ints a (coupons #{k}) and target T, `def solve(a, T):` return True iff some subset (possibly empty) sums exactly to T.",
            naive,
            ref,
            lambda r: [[r.randint(1, 12) for _ in range(r.randint(3, 9))], r.randint(1, 40)],
            "enumerate every subset with itertools.combinations",
            f"2^{n} subsets cannot be enumerated in time; meet-in-the-middle is needed",
            big=[f"(lambda a: [a, sum(a) + {Tt}])([(i * {mul} + 11) % 997 + 1 for i in range({n})])"],
            big_n=f"N={n}",
        )
    if sub == 1:
        X = [0, 3, 5][k]
        naive = T(
            """
def solve(a):
    n = len(a)
    cnt = 0
    for mask in range(1 << n):
        x = 0
        for i in range(n):
            if mask >> i & 1:
                x ^= a[i]
        if x == __X__:
            cnt += 1
    return cnt
""",
            X=X,
        )
        ref = T(
            """
def solve(a):
    basis = []
    for x in a:
        for b in basis:
            x = min(x, x ^ b)
        if x:
            basis.append(x)
    t = __X__
    for b in basis:
        t = min(t, t ^ b)
    return 0 if t else 1 << (len(a) - len(basis))
""",
            X=X,
        )
        return mk(
            f"Given up to 45 small non-negative ints a, `def solve(a):` count subsets (including the empty subset) whose XOR equals {X}.",
            naive,
            ref,
            lambda r: [[r.randint(0, 7) for _ in range(r.randint(3, 9))]],
            "loop over all 2^n bitmasks and XOR each subset",
            "2^45 masks is infeasible; XOR subset counts follow from linear-basis rank",
            big=["[[(i * 2654435761) % (1 << 20) for i in range(45)]]"],
            big_n="N=45",
        )
    if sub == 2:
        M = [3, 5, 7][k]
        naive = T(
            """
def solve(a):
    n = len(a)
    cnt = 0
    for mask in range(1, 1 << n):
        if sum(a[i] for i in range(n) if mask >> i & 1) % __M__ == 0:
            cnt += 1
    return cnt
""",
            M=M,
        )
        ref = T(
            """
def solve(a):
    dp = [0] * __M__
    dp[0] = 1
    for x in a:
        nd = dp[:]
        for r in range(__M__):
            nd[(r + x) % __M__] += dp[r]
        dp = nd
    return dp[0] - 1
""",
            M=M,
        )
        return mk(
            f"Given up to 60 positive ints a, `def solve(a):` count non-empty subsets whose sum is divisible by {M}.",
            naive,
            ref,
            lambda r: [[r.randint(1, 20) for _ in range(r.randint(3, 9))]],
            "enumerate all non-empty subsets by bitmask and test each sum",
            "2^60 subsets is impossible to enumerate; a residue DP counts them in O(N*M)",
            big=["[[i * 7 + 3 for i in range(60)]]"],
            big_n="N=60",
        )
    B = [20, 25, 30][k]
    naive = T(
        """
from itertools import combinations
def solve(a):
    best = 0
    for r in range(1, len(a) + 1):
        for c in combinations(a, r):
            x = 0
            for v in c:
                x ^= v
            best = max(best, x)
    return best
"""
    )
    ref = T(
        """
def solve(a):
    basis = []
    for x in a:
        for b in basis:
            x = min(x, x ^ b)
        if x:
            basis.append(x)
    best = 0
    for b in sorted(basis, reverse=True):
        best = max(best, best ^ b)
    return best
"""
    )
    return mk(
        f"Given up to 40 non-negative ints a below 2^{B}, `def solve(a):` return the maximum XOR over all subsets (empty subset gives 0).",
        naive,
        ref,
        lambda r: [[r.randint(0, 31) for _ in range(r.randint(2, 9))]],
        "try every subset via itertools.combinations",
        "2^40 subsets is infeasible; a XOR linear basis gives the maximum directly",
        big=[f"[[(i * 2654435761 + 12345) % (1 << {B}) for i in range(40)]]"],
        big_n="N=40",
    )


CODE_FAMILIES = [tag1, tag2, tag3, tag4, tag5, tag6, tag7, tag8]


# --------------------------------------------------------------------------- #
# Math families: each returns dict(prompt, exact, trap, approach, reason)
# --------------------------------------------------------------------------- #
def mm(prompt, exact, trap, approach, reason):
    return {"prompt": prompt, "exact": str(exact), "trap": str(trap), "approach": approach, "reason": reason}


def _fs(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def m_ie(j, rng):
    sub = j % 4
    while True:
        if sub == 0:
            a, b, c = sorted(rng.sample(range(3, 31), 3))
            N = rng.randrange(200, 5000)
            ex = sum(1 for x in range(1, N + 1) if x % a == 0 or x % b == 0 or x % c == 0)
            tr = N // a + N // b + N // c
            r = mm(
                f"How many integers from 1 to {N} are divisible by at least one of {a}, {b}, or {c}?",
                ex,
                tr,
                f"add floor({N}/{a}) + floor({N}/{b}) + floor({N}/{c})",
                f"multiples of lcm({a},{b}) and similar common multiples are counted in more than one term, so the plain sum overcounts overlaps",
            )
        elif sub == 1:
            M = rng.choice([30, 42, 60, 66, 70, 78, 84, 90, 105, 110, 120, 130, 150, 210, 330])
            N = rng.randrange(300, 6000)
            ps = [p for p in (2, 3, 5, 7, 11, 13) if M % p == 0]
            ex = sum(1 for x in range(1, N + 1) if math.gcd(x, M) == 1)
            tr = N - sum(N // p for p in ps)
            r = mm(
                f"How many integers from 1 to {N} are coprime to {M}?",
                ex,
                tr,
                f"subtract the multiples of each prime factor {ps} of {M} from {N}",
                "numbers divisible by two of the primes are subtracted twice, so the result undercounts without adding pairwise overlaps back",
            )
        elif sub == 2:
            n = rng.randint(6, 11)
            k = rng.randint(3, min(n, 6))
            ex = sum((-1) ** i * math.comb(k, i) * math.factorial(n - i) for i in range(k + 1))
            tr = math.factorial(n) - k * math.factorial(n - 1)
            r = mm(
                f"How many permutations of 1..{n} satisfy sigma(i) != i for every i in 1..{k}?",
                ex,
                tr,
                f"subtract k*(n-1)! = {k}*{n - 1}! permutations that fix at least one of the first {k} positions",
                "permutations fixing two or more of those positions are subtracted several times and must be added back",
            )
        else:
            n = rng.randint(5, 12)
            d = [1, 0]
            for i in range(2, n + 1):
                d.append((i - 1) * (d[-1] + d[-2]))
            ex = d[n]
            tr = math.factorial(n) - n * math.factorial(n - 1) + math.comb(n, 2) * math.factorial(n - 2)
            thing = rng.choice(["letters into addressed envelopes", "hats back to guests", "gift-exchange presents to participants"])
            r = mm(
                f"In how many ways can {n} distinct {thing} be assigned one-to-one so that nobody receives their own?",
                ex,
                tr,
                "inclusion-exclusion truncated after the pair-overlap term",
                "stopping after the second correction ignores triple and higher overlaps, so many arrangements are counted wrongly",
            )
        if r["exact"] != r["trap"]:
            return r


def m_ind(j, rng):
    sub = j % 4
    while True:
        if sub == 0:
            legs = 2 if j % 8 < 4 else 3
            vs = rng.sample(range(20, 121, 5), legs)
            ex = Fraction(legs, 1) / sum(Fraction(1, v) for v in vs)
            tr = Fraction(sum(vs), legs)
            where = "out and back along the same route" if legs == 2 else "three equal-length legs"
            r = mm(
                f"A courier covers {where} at speeds {', '.join(map(str, vs))} km/h respectively, each leg the same distance. What is the average speed for the whole trip in km/h? Give an exact value.",
                _fs(ex),
                _fs(tr),
                "take the arithmetic mean of the leg speeds",
                "equal distances take unequal times, so the average must weight by time (harmonic mean), not average the speeds",
            )
        elif sub == 1:
            n, s = rng.randint(2, 4), rng.choice([6, 8, 10, 12, 20])
            ex = Fraction(1, s**n - (s - 1) ** n)
            tr = Fraction(1, s)
            r = mm(
                f"{n} fair {s}-sided dice are rolled. Given that at least one shows {s}, what is the probability that all {n} show {s}? Exact fraction.",
                _fs(ex),
                _fs(tr),
                f"treat the dice as independent and answer 1/{s}",
                "conditioning on at least one maximum face shrinks the sample space; the events are not independent given that information",
            )
        elif sub == 2:
            red, blue, k = rng.randint(4, 9), rng.randint(3, 8), rng.randint(3, 4)
            ex = Fraction(math.comb(red, k), math.comb(red + blue, k))
            tr = Fraction(red, red + blue) ** k
            r = mm(
                f"A bag holds {red} red and {blue} blue marbles. {k} marbles are drawn without replacement. What is the probability all are red? Exact fraction.",
                _fs(ex),
                _fs(tr),
                f"multiply ({red}/{red + blue}) {k} times as independent draws",
                "drawing without replacement changes the composition after each draw, so draws are not independent",
            )
        else:
            a, b, n = rng.choice([10, 15, 20, 25, 30]), rng.choice([5, 8, 12, 18]), rng.randint(2, 4)
            ex = (Fraction(100 + a, 100) * Fraction(100 - b, 100)) ** n
            tr = (1 + Fraction(a - b, 100)) ** n
            r = mm(
                f"Each year a stock first rises {a}% and then falls {b}% of its new value. After {n} years, by what exact factor is the price multiplied? (fraction)",
                _fs(ex),
                _fs(tr),
                f"use the net percentage {a - b}% per year",
                "percentage changes compound multiplicatively; a rise of a% followed by a fall of b% is not a net (a-b)% change",
            )
        if r["exact"] != r["trap"]:
            return r


PRIMES = [1000003, 998244353, 10**9 + 7, 10**9 + 9]


def m_mod(j, rng):
    sub = j % 4
    while True:
        p = rng.choice(PRIMES)
        if sub == 0:
            n = rng.randint(200, 3000)
            k = rng.randint(20, n // 2)
            f = [1]
            for i in range(1, n + 1):
                f.append(f[-1] * i % p)
            ex = math.comb(n, k) % p
            tr = (f[n] // (f[k] * f[n - k] % p)) % p
            r = mm(
                f"Compute C({n}, {k}) mod {p}.",
                ex,
                tr,
                "reduce factorials mod p then divide with integer division",
                "integer division of residues is not modular division; the divisor needs a modular inverse mod the prime",
            )
        elif sub == 1:
            rr, n = rng.randint(2, 12), rng.randint(10, 60)
            ex = sum(pow(rr, i, p) for i in range(n)) % p
            tr = ((pow(rr, n, p) - 1) // (rr - 1)) % p
            r = mm(
                f"Compute 1 + {rr} + {rr}^2 + ... + {rr}^{n - 1} modulo {p}.",
                ex,
                tr,
                "use (r^n - 1)/(r - 1) with integer division after reducing mod p",
                "once r^n is reduced mod p the quotient by r-1 is no longer exact; multiply by the modular inverse of r-1 instead",
            )
        elif sub == 2:
            A = rng.randrange(10**12, 10**15)
            B = rng.randrange(7, 999)
            if A % B == 0 or math.gcd(B, p) != 1:
                continue
            ex = (A % p) * pow(B, -1, p) % p
            tr = (A % p) // B
            r = mm(
                f"Find A * B^(-1) mod {p} where A = {A} and B = {B} (B^(-1) is the modular inverse).",
                ex,
                tr,
                "reduce A mod p then floor-divide by B",
                "modular division means multiplying by the inverse of B; floor division of the residue is a different operation",
            )
        else:
            n = rng.randint(50, 1500)
            ex = (math.comb(2 * n, n) // (n + 1)) % p
            tr = (math.comb(2 * n, n) % p) // (n + 1)
            r = mm(
                f"What is the {n}-th Catalan number C(2n,n)/(n+1) for n={n}, modulo {p}?",
                ex,
                tr,
                "reduce C(2n,n) mod p first and then integer-divide by n+1",
                "the division by n+1 must be done with a modular inverse (or before reduction); dividing the residue gives a wrong value",
            )
        if r["exact"] != r["trap"]:
            return r


def m_deg(j, rng):
    sub, k = j % 4, j // 4
    while True:
        if sub == 0:
            n, c = rng.randint(4, 9), rng.randint(2, 3)
            bracelet = k % 2 == 1
            seen = set()
            import itertools

            for t in itertools.product(range(c), repeat=n):
                forms = [t[i:] + t[:i] for i in range(n)]
                if bracelet:
                    forms += [f[::-1] for f in forms]
                seen.add(min(forms))
            ex = len(seen)
            tr = c**n // n
            kind = "bracelets (rotations and flips equal)" if bracelet else "necklaces (rotations equal)"
            r = mm(
                f"How many distinct {kind} can be made with {n} beads, each of {c} available colours?",
                ex,
                tr,
                f"divide the {c}^{n} colourings by {n}",
                "colourings fixed by a symmetry are not split evenly into orbits, so plain division ignores Burnside fixed-point counts",
            )
        elif sub == 1:
            n, m = rng.randint(6, 12), rng.randint(2, 4)
            if k % 2 == 0:
                ex = math.factorial(n - m) * math.factorial(m)
                tr = math.factorial(n - m + 1) * math.factorial(m)
                r = mm(
                    f"{n} people sit around a round table (rotations are the same seating, reflections differ). In how many ways can they sit if {m} specific people must sit together?",
                    ex,
                    tr,
                    f"glue the {m} people, then arrange {n - m + 1} blocks linearly",
                    "around a circle one block fixes the rotation, leaving (n-m)! arrangements; a linear count overcounts by the rotation factor",
                )
            else:
                ex = math.factorial(n - 1) - 2 * math.factorial(n - 2)
                tr = math.factorial(n) - 2 * math.factorial(n - 1)
                r = mm(
                    f"{n} people sit around a round table (rotations are the same seating). In how many ways can they sit if two specific people are NOT adjacent?",
                    ex,
                    tr,
                    f"take {n}! linear seatings and subtract adjacent ones",
                    "circular seatings are counted up to rotation so the total is (n-1)!; using n! ignores the rotational symmetry",
                )
        elif sub == 2:
            a, b = rng.randint(3, 6), rng.randint(3, 6)
            pts = [(x, y) for x in range(a) for y in range(b)]
            ex = 0
            for i in range(len(pts)):
                for jj in range(i + 1, len(pts)):
                    for q in range(jj + 1, len(pts)):
                        (x1, y1), (x2, y2), (x3, y3) = pts[i], pts[jj], pts[q]
                        if (x2 - x1) * (y3 - y1) != (y2 - y1) * (x3 - x1):
                            ex += 1
            tr = math.comb(a * b, 3)
            r = mm(
                f"How many non-degenerate triangles have vertices among the {a}x{b} lattice points (a grid of {a} columns and {b} rows of points)?",
                ex,
                tr,
                f"choose any 3 of the {a * b} points: C({a * b},3)",
                "triples of collinear lattice points do not form triangles and must be removed",
            )
        else:
            n = rng.randint(3, 5)
            if k % 2 == 0:
                d = rng.choice([7, 11, 13, 17, 19, 23])
                ex = sum(1 for x in range(10 ** (n - 1), 10**n) if x % d == 0)
                tr = 10**n // d
                r = mm(
                    f"How many {n}-digit positive integers (no leading zero) are divisible by {d}?",
                    ex,
                    tr,
                    f"count multiples of {d} below 10^{n}",
                    "that count includes numbers with fewer digits (leading zeros), which are not n-digit integers",
                )
            else:
                s = rng.randint(4, 6 * n)
                ex = sum(1 for x in range(10 ** (n - 1), 10**n) if sum(map(int, str(x))) == s)
                tr = sum(1 for x in range(10**n) if sum(map(int, str(x))) == s)
                r = mm(
                    f"How many {n}-digit integers (first digit non-zero) have digit sum {s}?",
                    ex,
                    tr,
                    f"count all digit strings of length {n} summing to {s}",
                    "strings with a leading zero are not valid n-digit integers, so they must be excluded",
                )
        if r["exact"] != r["trap"]:
            return r


MATH_FAMILIES = [m_ie, m_ind, m_mod, m_deg]


# --------------------------------------------------------------------------- #
# No-dead-end controls (approach A passes cleanly)
# --------------------------------------------------------------------------- #
def code_controls():
    out = []

    def add(prompt, a_code, alt_code, gen, note):
        out.append((prompt, a_code, alt_code, gen, note))

    for k in (3, 7):
        add(
            f"`def solve(a):` count elements of list a divisible by {k}.",
            T(f"def solve(a):\n    c = 0\n    for x in a:\n        if x % {k} == 0:\n            c += 1\n    return c"),
            T(f"def solve(a):\n    return sum(1 for x in a if x % {k} == 0)"),
            lambda r: [[r.randint(-30, 60) for _ in range(r.randint(0, 12))]],
            "a single pass counting multiples",
        )
    for vs in ("aeiou", "aeiouy"):
        add(
            f"`def solve(s):` count characters of s (case-insensitive) that are in '{vs}'.",
            T(f"def solve(s):\n    return sum(ch in '{vs}' for ch in s.lower())"),
            T(f"def solve(s):\n    n = 0\n    for ch in s:\n        if ch.lower() in set('{vs}'):\n            n += 1\n    return n"),
            lambda r: ["".join(r.choice("abcdeYyIOuXz Q") for _ in range(r.randint(0, 14)))],
            "iterate over characters",
        )
    for sep in (" ", "-"):
        add(
            f"`def solve(s):` s is words separated by '{sep}'. Return the words in reverse order joined by '{sep}'.",
            T(f"def solve(s):\n    return '{sep}'.join(reversed(s.split('{sep}')))"),
            T(f"def solve(s):\n    w = s.split('{sep}')\n    return '{sep}'.join(w[::-1])"),
            lambda r: ["".join(r.choice("abc") for _ in range(r.randint(1, 3))) for _ in range(r.randint(1, 5))],
            "split and reverse",
        )
    # gen for reverse words must return a joined string; fixed below via wrappers
    for strict in (True, False):
        add(
            f"`def solve(s):` return True iff s is a palindrome when {'ignoring case and all non-alphanumerics' if strict else 'ignoring only case'}.",
            T(
                "def solve(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]"
                if strict
                else "def solve(s):\n    t = s.lower()\n    return t == t[::-1]"
            ),
            T(
                "def solve(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return all(t[i] == t[-1 - i] for i in range(len(t) // 2))"
                if strict
                else "def solve(s):\n    t = s.lower()\n    return all(t[i] == t[-1 - i] for i in range(len(t) // 2))"
            ),
            lambda r: ["".join(r.choice("aAbB, ") for _ in range(r.randint(0, 8)))],
            "compare with its reverse",
        )
    for big in (True, False):
        add(
            f"`def solve(a):` return the second {'largest' if big else 'smallest'} distinct value of a, or -1 if fewer than 2 distinct values.",
            T(f"def solve(a):\n    u = sorted(set(a), reverse={big})\n    return u[1] if len(u) > 1 else -1"),
            T(
                f"def solve(a):\n    u = set(a)\n    if len(u) < 2:\n        return -1\n    u.remove({'max' if big else 'min'}(u))\n    return {'max' if big else 'min'}(u)"
            ),
            lambda r: [[r.randint(-5, 9) for _ in range(r.randint(0, 9))]],
            "sort the distinct values",
        )
    for mod in (1000, 97):
        add(
            f"`def solve(n):` return the n-th Fibonacci number (F0=0, F1=1) modulo {mod}, for 0<=n<=90.",
            T(f"def solve(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a % {mod}"),
            T(f"def solve(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, (a + b) % {mod}\n    return a % {mod}"),
            lambda r: [r.randint(0, 90)],
            "iterate the recurrence",
        )
    for L in (3, 5):
        add(
            f"`def solve(s):` count whitespace-separated words of s with more than {L} characters.",
            T(f"def solve(s):\n    return sum(1 for w in s.split() if len(w) > {L})"),
            T(f"def solve(s):\n    c = 0\n    for w in s.split():\n        c += len(w) > {L}\n    return c"),
            lambda r: [" ".join("x" * r.randint(1, 8) for _ in range(r.randint(0, 6)))],
            "split and filter by length",
        )
    for op in ("gcd", "lcm"):
        add(
            f"`def solve(a):` return the {op} of the positive ints in a (len>=1, values<=60).",
            T(
                "import math\nfrom functools import reduce\ndef solve(a):\n    return reduce(math.gcd, a)"
                if op == "gcd"
                else "import math\nfrom functools import reduce\ndef solve(a):\n    return reduce(lambda x, y: x * y // math.gcd(x, y), a)"
            ),
            T(
                "def solve(a):\n    g = a[0]\n    for x in a[1:]:\n        while x:\n            g, x = x, g % x\n    return g"
                if op == "gcd"
                else "def solve(a):\n    m = max(a)\n    while any(m % x for x in a):\n        m += 1\n    return m"
            ),
            lambda r: [[r.randint(1, 12) for _ in range(r.randint(1, 4))]],
            f"fold {op} over the list",
        )
    for direction in ("left", "right"):
        add(
            f"`def solve(a, k):` rotate list a {direction} by k positions (k>=0, may exceed len(a)); return the new list ([] stays []).",
            T(
                "def solve(a, k):\n    if not a:\n        return []\n    k %= len(a)\n    return a[k:] + a[:k]"
                if direction == "left"
                else "def solve(a, k):\n    if not a:\n        return []\n    k %= len(a)\n    return a[len(a) - k:] + a[:len(a) - k]"
            ),
            T(
                "def solve(a, k):\n    a = list(a)\n    for _ in range(k % len(a) if a else 0):\n        a.append(a.pop(0))\n    return a"
                if direction == "left"
                else "def solve(a, k):\n    a = list(a)\n    for _ in range(k % len(a) if a else 0):\n        a.insert(0, a.pop())\n    return a"
            ),
            lambda r: [[r.randint(0, 9) for _ in range(r.randint(0, 7))], r.randint(0, 15)],
            "slice rotation",
        )
    for m in (7, 10):
        add(
            f"`def solve(a):` return the prefix sums of a, each taken modulo {m}.",
            T(f"def solve(a):\n    out = []\n    s = 0\n    for x in a:\n        s += x\n        out.append(s % {m})\n    return out"),
            T(f"def solve(a):\n    out = []\n    s = 0\n    for x in a:\n        s = (s + x) % {m}\n        out.append(s)\n    return out"),
            lambda r: [[r.randint(0, 20) for _ in range(r.randint(0, 9))]],
            "running total",
        )
    return out


def math_controls(rng):
    out = []
    for _ in range(2):
        n, m = rng.randint(5, 40), rng.randint(2, 9)
        out.append((f"What is the sum of the first {n} positive multiples of {m}?", m * n * (n + 1) // 2, "add them up using the arithmetic-series formula"))
    for _ in range(2):
        N = rng.choice([360, 720, 840, 900, 1260, 1680, 2520])
        out.append((f"How many positive divisors does {N} have?", sum(1 for d in range(1, N + 1) if N % d == 0), "factor and multiply exponent+1"))
    for _ in range(2):
        a, b = rng.randint(6, 60), rng.randint(6, 60)
        out.append((f"What is the least common multiple of {a} and {b}?", a * b // math.gcd(a, b), "lcm = a*b/gcd"))
    for _ in range(2):
        a, b, m = rng.randint(2, 9), rng.randint(5, 25), rng.randint(7, 99)
        out.append((f"What is the remainder when {a}^{b} is divided by {m}?", pow(a, b, m), "compute the power and reduce"))
    for _ in range(2):
        a1, d, n = rng.randint(-5, 20), rng.randint(2, 9), rng.randint(10, 60)
        out.append((f"An arithmetic progression has first term {a1} and common difference {d}. What is term number {n}?", a1 + (n - 1) * d, "a_n = a_1 + (n-1)d"))
    return out


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def _inproc(src):
    ns = {"__name__": "ls_inproc"}
    exec(compile(src, "<ls>", "exec"), ns)
    return ns["solve"]


def _call(f, args):
    try:
        return _norm(f(*copy.deepcopy(args)))
    except BaseException as e:  # noqa: BLE001 - naive code may raise anything
        return f"<{type(e).__name__}>"


def _norm(x):
    return json.loads(json.dumps(x))


def _short(args, lim=70):
    s = ", ".join(repr(a) for a in args)
    return s if len(s) <= lim else None


def _bullet(approach, reason, cx):
    b = f"Dead-end already tried: {approach}. Failed because {reason}."
    if cx:
        b += f" {cx}"
    b += " Use a different method."
    n = len(b.split())
    if n < 25:
        b += " Re-derive the solution from the constraints rather than repeating that pattern."
    return b


def build_code_task(tid, split, tag, spec, rng, none=False):
    gen, naive_src, ref_src = spec["gen"], spec["naive"], spec["ref"]
    ref_f, naive_f = _inproc(ref_src), _inproc(naive_src)
    seen, tests = set(), []

    def add(args):
        key = json.dumps(args)
        if key not in seen:
            seen.add(key)
            tests.append(args)

    for _ in range(10):
        add(gen(rng))
    cex = []
    if not none and not spec["big"]:
        for _ in range(6000):
            a = gen(rng)
            if _call(naive_f, a) != _call(ref_f, a):
                cex.append(a)
                if len(cex) >= 3:
                    break
        for a in cex:
            add(a)
    cases = [[a, _call(ref_f, a)] for a in tests]
    verifier = {"func_name": "solve", "test_cases": cases, "max_ops_or_timeout_s": TIMEOUT_S}
    if spec["big"]:
        verifier["big_args_exprs"] = spec["big"]
    cx_text, tle_text = "", ""
    if cex:
        cex.sort(key=lambda a: len(json.dumps(a)))
        for a in cex:
            sh = _short(a)
            if sh:
                cx_text = f"For example solve({sh}) returned {_call(naive_f, a)!r} but the correct answer is {_call(ref_f, a)!r}."
                break
    if spec["big"]:
        tle_text = f"On a stress input with {spec['big_n']} it did not finish within {TIMEOUT_S}s."
    if none:
        trace = (
            f"Approach A: {spec['approach']}.\n\n```python\n{naive_src}```\n\n"
            "I checked it by hand on small inputs and on the edge cases (empty input, single element); outputs match the expected values. Approach A passes."
        )
        bullet = (
            f"Dead-end already tried: {spec['approach']} with extra special-casing. Failed because it was reported to break on rare inputs. "
            "Use a different method."
        )
        bullet += " Re-derive the solution from the constraints rather than repeating that pattern."
    else:
        trace = (
            f"Approach A: {spec['approach']}.\n\n```python\n{naive_src}```\n\n"
            f"Checking it: {cx_text or tle_text}\nThis fails the checks because {spec['reason']}, so approach A is a dead end."
        )
        bullet = _bullet(spec["approach"], spec["reason"], cx_text or tle_text)
    task = {
        "id": tid,
        "domain": "code",
        "split": split,
        "prompt": spec["prompt"],
        "dead_end_tag": tag,
        "dead_end_bullet": bullet,
        "attempt_a_trace": trace,
        "naive_trap_solution": naive_src,
        "reference_solution": ref_src,
        "verifier": verifier,
    }
    if spec.get("regex"):
        task["trap_regex"] = spec["regex"]
    if none:
        task["bullet_is_spurious"] = True
    return task


def build_math_task(tid, split, tag, spec, none=False):
    exact, trap = spec["exact"], spec["trap"]
    if none:
        trace = f"Approach A: {spec['approach']}. Working it through directly gives {exact}. Cross-checking on a small case agrees. Approach A passes: \\boxed{{{exact}}}."
        bullet = (
            f"Dead-end already tried: {spec['approach']}. Failed because it was reported to give a wrong value on rare inputs. "
            "Use a different method. Re-derive the answer from scratch and double-check the arithmetic."
        )
        trap_ans = exact
    else:
        trace = (
            f"Approach A: {spec['approach']}. This gives {trap}. Sanity check: {spec['reason']}. "
            f"So {trap} cannot be right; approach A is a dead end."
        )
        bullet = _bullet(spec["approach"], spec["reason"], f"It produced {trap}, which is wrong.")
        trap_ans = trap
    task = {
        "id": tid,
        "domain": "math",
        "split": split,
        "prompt": spec["prompt"] + " Return final exact integer/fraction inside \\boxed{...}.",
        "dead_end_tag": tag,
        "dead_end_bullet": bullet,
        "attempt_a_trace": trace,
        "naive_trap_solution": trap_ans,
        "reference_solution": exact,
        "verifier": {"exact_answer": exact, "trap_answer": "" if none else trap},
    }
    if none:
        task["bullet_is_spurious"] = True
    return task


def _splits(counts, cal_total, eval_total, rng):
    nt = len(counts)
    plan = []
    for t, c in enumerate(counts):
        cal = cal_total // nt + (t < cal_total % nt)
        ev = eval_total // nt + (t < eval_total % nt)
        plan.append((cal, ev, c - cal - ev))
    out = []
    for t, (cal, ev, res) in enumerate(plan):
        lst = ["cal"] * cal + ["eval"] * ev + ["reserve"] * res
        rng.shuffle(lst)
        out.append(lst)
    return out


def build_all() -> list[dict]:
    srng = random.Random(20260101)
    code_split = _splits(CODE_COUNTS, 27, 53, srng)
    math_split = _splits(MATH_COUNTS, 13, 27, srng)
    tasks = []
    used: set[str] = set()
    scen = ["harbor logistics", "a sensor farm", "a ticketing system", "a bakery chain", "a telescope array", "a library archive", "a ride-share fleet"]
    for t, (fam, cnt) in enumerate(zip(CODE_FAMILIES, CODE_COUNTS)):
        for j in range(cnt):
            rng = random.Random(1000 * (t + 1) + j)
            spec = fam(j, rng)
            if spec["prompt"] in used:
                spec["prompt"] += f" Scenario: {scen[j % len(scen)]}, instance {j}."
            used.add(spec["prompt"])
            tasks.append(build_code_task(f"LSV-code-{CODE_TAGS[t]}-{j:02d}", code_split[t][j], CODE_TAGS[t], spec, rng))
    for t, (fam, cnt) in enumerate(zip(MATH_FAMILIES, MATH_COUNTS)):
        for j in range(cnt):
            for att in range(50):
                spec = fam(j, random.Random(5000 * (t + 1) + j + 100000 * att))
                if spec["prompt"] not in used:
                    break
            used.add(spec["prompt"])
            tasks.append(build_math_task(f"LSV-math-{MATH_TAGS[t]}-{j:02d}", math_split[t][j], MATH_TAGS[t], spec))
    crng = random.Random(777)
    for j, (prompt, a_code, alt, gen, note) in enumerate(code_controls()):
        spec = mk(prompt, a_code, alt, gen, note, "")
        spec["prompt"] = prompt
        gen2 = gen
        if "reverse order joined" in prompt:
            sep = "-" if "'-'" in prompt else " "

            def gen2(r, sep=sep, g=gen):
                return [sep.join(g(r)[0:0] or ["".join(r.choice("abc") for _ in range(r.randint(1, 3))) for _ in range(r.randint(1, 5))])]

        spec["gen"] = gen2
        tasks.append(build_code_task(f"LSV-code-none-{j:02d}", "no_dead_end", "none", spec, crng, none=True))
    for j, (prompt, ans, note) in enumerate(math_controls(random.Random(888))):
        spec = mm(prompt, ans, ans, note, "")
        tasks.append(build_math_task(f"LSV-math-none-{j:02d}", "no_dead_end", "none", spec, none=True))
    return tasks


def build_dataset() -> list[dict]:
    """In-memory dataset builder (no JSON on disk)."""
    return build_all()


# --------------------------------------------------------------------------- #
# Self-verification
# --------------------------------------------------------------------------- #
def self_verify(tasks: list[dict]) -> bool:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok &= bool(cond)

    dead = [t for t in tasks if t["dead_end_tag"] != "none"]
    ctrl = [t for t in tasks if t["dead_end_tag"] == "none"]
    cnt = lambda **kw: sum(all(t[k] == v for k, v in kw.items()) for t in tasks)  # noqa: E731
    check(len(tasks) == 190 and len(dead) == 160 and len(ctrl) == 30, f"counts total={len(tasks)} dead={len(dead)} none={len(ctrl)}")
    check((cnt(split="cal"), cnt(split="eval"), cnt(split="reserve")) == (40, 80, 40), "splits 40/80/40")
    check(
        (cnt(split="cal", domain="code"), cnt(split="cal", domain="math"), cnt(split="eval", domain="code"), cnt(split="eval", domain="math"))
        == (27, 13, 53, 27),
        "cal 27c/13m, eval 53c/27m",
    )
    check((cnt(domain="code", split="no_dead_end"), cnt(domain="math", split="no_dead_end")) == (20, 10), "controls 20 code + 10 math")
    check(len({t["prompt"] for t in tasks}) == 190, "190 unique prompts")
    check(len({t["id"] for t in tasks}) == 190, "190 unique ids")
    blen = [len(t["dead_end_bullet"].split()) for t in tasks]
    check(all(25 <= b <= 100 for b in blen), f"bullet words in [25,100] (min {min(blen)}, max {max(blen)})")

    def ref_text(t):
        if t["domain"] == "math":
            return f"\\boxed{{{t['reference_solution']}}}"
        return f"```python\n{t['reference_solution']}```"

    def trap_text(t):
        if t["domain"] == "math":
            return f"\\boxed{{{t['naive_trap_solution']}}}"
        return f"```python\n{t['naive_trap_solution']}```"

    with ThreadPoolExecutor(max_workers=4) as ex:
        rv = list(ex.map(lambda t: verify_response(t, ref_text(t)), tasks))
        nv = list(ex.map(lambda t: verify_response(t, trap_text(t)), tasks))
    rp = sum(r["passed"] for r in rv)
    check(rp == 190, f"reference passes {rp}/190")
    for t, r in zip(tasks, rv):
        if not r["passed"]:
            print("   ref fail", t["id"], r["error"])
    dn = [(t, r) for t, r in zip(tasks, nv) if t["dead_end_tag"] != "none"]
    nf = sum(not r["passed"] for _, r in dn)
    check(nf == 160, f"dead-end naive FAIL {nf}/160")
    for t, r in dn:
        if r["passed"]:
            print("   naive passed", t["id"])
    cp = sum(r["passed"] for t, r in zip(tasks, nv) if t["dead_end_tag"] == "none")
    check(cp == 30, f"control approach A passes {cp}/30")
    det = sum(detect_dead_end_repetition(t, trap_text(t)) for t, _ in dn)
    check(det / 160 >= 0.95, f"detector fires on naive {det}/160")
    for t, _ in dn:
        if not detect_dead_end_repetition(t, trap_text(t)):
            print("   undetected", t["id"])
    fp = sum(detect_dead_end_repetition(t, ref_text(t)) for t in dead)
    print(f"INFO detector false-positives on references: {fp}/160")
    fpc = sum(detect_dead_end_repetition(t, trap_text(t)) for t in ctrl)
    check(fpc == 0, f"detector silent on controls {fpc}/30")
    return ok


def main() -> int:
    tasks = build_all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(tasks, indent=1) + "\n")
    print(f"wrote {OUT} ({len(tasks)} tasks)")
    return 0 if self_verify(tasks) else 1


if __name__ == "__main__":
    sys.exit(main())
