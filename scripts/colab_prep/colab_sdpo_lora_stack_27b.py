"""COLAB-SDPO-LORA-STACK-PILOT-1, a single-GPU Qwen3.8 text-only adapter pilot."""
from __future__ import annotations

import argparse
import ast
import difflib
import gc
import importlib.util
import json
import math
import multiprocessing
import os
import re
import shutil
import statistics
import subprocess
import tarfile
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

if __package__:
    from . import colab_premiselift_sdpo_qwen3_4b as reference
    from . import colab_stablereinforce_tam_vs_sdpo as common
    from . import sdpo_stack_decontam_retention as p12
else:
    import colab_premiselift_sdpo_qwen3_4b as reference
    import colab_stablereinforce_tam_vs_sdpo as common
    import sdpo_stack_decontam_retention as p12

TASK = "COLAB-SDPO-LORA-STACK-PILOT-1"
MODEL = "Qwen/Qwen3.8-27B"
REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
GGUF_NAME = "qwen38_27b_sdpo_bugfix_r16.gguf"
BASE, STACK = ARMS = ("base", "sdpo_stack_27b")
LAYER_TYPES = tuple("full_attention" if i % 4 == 3 else "linear_attention" for i in range(64))
TARGETS = dict(zip(p12.TARGET_MODULES,
                   ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"),
                   strict=True))
TEST_TIMEOUT = 5
EVAL_DRAWS = 4
KLD_LIMIT = .10
GUARD_FLOOR = .80
LOGIT_CHUNK = 32


@dataclass(frozen=True)
class Bug:
    signature: str
    contract: str
    buggy_body: str
    fixed_body: str
    tests: str

    @property
    def name(self):
        return self.signature.partition("(")[0]

    def source(self, fixed=False):
        body = self.fixed_body if fixed else self.buggy_body
        return f"def {self.signature}:\n" + "".join(f"    {line}\n" for line in body.splitlines())

    @property
    def prompt(self):
        return (f"Repair this Python function. {self.contract}\n"
                "Return a complete patched function or a single-file unified diff in a Python code fence.\n"
                f"```python\n{self.source()}```")

    @property
    def patch(self):
        return "".join(difflib.unified_diff(self.source().splitlines(True),
                                          self.source(True).splitlines(True),
                                          fromfile="a/solution.py", tofile="b/solution.py"))


# Each fixture has a separate behavioral contract and at least two executable oracles.
TRAIN = (
    Bug("page_count(total, size)", "Return how many pages hold total items, including a partial page.",
        "return total // size", "return (total + size - 1) // size",
        "page_count(21, 10) == 3\npage_count(0, 10) == 0"),
    Bug("first_enabled(flags)", "Return the index of the first truthy flag, or None.",
        "return next(i for i, flag in enumerate(flags) if flag)",
        "return next((i for i, flag in enumerate(flags) if flag), None)",
        "first_enabled([0, False]) is None\nfirst_enabled([0, 1, 1]) == 1"),
    Bug("with_header(headers, key, value)", "Return a copy updated with the supplied header.",
        "headers[key] = value\nreturn headers", "result = dict(headers)\nresult[key] = value\nreturn result",
        "h = {'a': 1}\nwith_header(h, 'b', 2) == {'a': 1, 'b': 2}\nh == {'a': 1}"),
    Bug("parse_host(authority)", "Strip a port from a host; support bracketed IPv6 literals.",
        "return authority.split(':')[0]",
        "if authority.startswith('['):\n    return authority[1:authority.index(']')]\nreturn authority.split(':')[0]",
        "parse_host('[::1]:443') == '::1'\nparse_host('localhost:80') == 'localhost'"),
    Bug("remember(cache, key, value, capacity)", "Update an ordered dict cache with MRU at the end and evict oldest.",
        "cache[key] = value\nif len(cache) > capacity:\n    del cache[next(iter(cache))]\nreturn cache",
        "cache.pop(key, None)\ncache[key] = value\nif len(cache) > capacity:\n    "
        "del cache[next(iter(cache))]\nreturn cache",
        "list(remember(dict(a=1, b=2), 'a', 3, 2)) == ['b', 'a']\n"
        "remember(dict(a=1), 'b', 2, 1) == {'b': 2}"),
    Bug("retry_delays(attempts, initial, cap)", "Return exponential retry delays starting at initial and capped.",
        "return [min(cap, initial * 2 ** (i + 1)) for i in range(attempts)]",
        "return [min(cap, initial * 2 ** i) for i in range(attempts)]",
        "retry_delays(4, 2, 5) == [2, 4, 5, 5]\nretry_delays(0, 2, 5) == []"),
    Bug("combine_ranges(ranges)", "Merge overlapping or touching closed intervals in sorted order.",
        "out = []\nfor a, b in sorted(ranges):\n    if out and a <= out[-1][1]:\n        "
        "out[-1] = (out[-1][0], b)\n    else:\n        out.append((a, b))\nreturn out",
        "out = []\nfor a, b in sorted(ranges):\n    if out and a <= out[-1][1]:\n        "
        "out[-1] = (out[-1][0], max(out[-1][1], b))\n    else:\n        out.append((a, b))\nreturn out",
        "combine_ranges([(2, 3), (1, 9), (8, 10)]) == [(1, 10)]\n"
        "combine_ranges([(4, 6), (0, 1)]) == [(0, 1), (4, 6)]"),
    Bug("coerce_enabled(value)", "Accept booleans and case-insensitive 'true'/'false' strings; otherwise return None.",
        "return bool(value)",
        "if isinstance(value, bool):\n    return value\nif isinstance(value, str):\n    "
        "return {'true': True, 'false': False}.get(value.lower())\nreturn None",
        "coerce_enabled('FALSE') is False\ncoerce_enabled('no') is None\ncoerce_enabled(True) is True"),
    Bug("rounded_cents(numerator, denominator)", "Round a nonnegative rational dollar amount to cents, ties upward.",
        "return round(100 * numerator / denominator)",
        "return (200 * numerator + denominator) // (2 * denominator)",
        "rounded_cents(1, 8) == 13\nrounded_cents(1, 3) == 33"),
    Bug("escaped_field(value)", "Escape a TSV field by escaping backslashes, tabs, and newlines in that order.",
        r"return value.replace('\t', '\\t').replace('\n', '\\n').replace('\\', '\\\\')",
        r"return value.replace('\\', '\\\\').replace('\t', '\\t').replace('\n', '\\n')",
        r"escaped_field('a\tb\nc') == 'a\\tb\\nc'" "\n" r"escaped_field('a\\b') == 'a\\\\b'"),
    Bug("chunk_stream(items, width)", "Partition a sequence into lists of width, retaining a short final chunk.",
        "return [list(items[i:i + width]) for i in range(0, len(items) - width + 1, width)]",
        "return [list(items[i:i + width]) for i in range(0, len(items), width)]",
        "chunk_stream((1, 2, 3), 2) == [[1, 2], [3]]\nchunk_stream([], 2) == []"),
    Bug("discounted_price(price, promo)", "Use promo when supplied, including a zero promotional price.",
        "return promo or price", "return price if promo is None else promo",
        "discounted_price(5, 0) == 0\ndiscounted_price(5, None) == 5"),
    Bug("common_prefix(left, right)", "Return the longest shared character prefix of two strings.",
        "return ''.join(a for a, b in zip(left, right) if a == b)",
        "i = 0\nwhile i < min(len(left), len(right)) and left[i] == right[i]:\n    i += 1\nreturn left[:i]",
        "common_prefix('abXtail', 'abYtail') == 'ab'\ncommon_prefix('one', 'on') == 'on'"),
    Bug("rank_events(events)", "Sort (time, priority) pairs by time ascending and priority descending.",
        "return sorted(events)", "return sorted(events, key=lambda event: (event[0], -event[1]))",
        "rank_events([(2, 9), (1, 2), (1, 3)]) == [(1, 3), (1, 2), (2, 9)]\nrank_events([]) == []"),
    Bug("inclusive_window(values, start, end)", "Return positions start through end, inclusive, for nonnegative indices.",
        "return values[start:end]", "return values[start:end + 1]",
        "inclusive_window([0, 1, 2, 3], 1, 2) == [1, 2]\ninclusive_window('abc', 0, 0) == 'a'"),
    Bug("decode_hex_byte(text)", "Parse exactly two hexadecimal digits or return None for malformed input.",
        "return int(text, 16)",
        "if len(text) != 2 or any(c not in '0123456789abcdefABCDEF' for c in text):\n    "
        "return None\nreturn int(text, 16)",
        "decode_hex_byte('+a') is None\ndecode_hex_byte('ff') == 255\ndecode_hex_byte('xyz') is None"),
    Bug("inventory_diff(old, new)", "Return nonzero signed quantity changes, including removed SKUs.",
        "return {k: v - old.get(k, 0) for k, v in new.items() if v != old.get(k, 0)}",
        "return {k: new.get(k, 0) - old.get(k, 0) for k in old.keys() | new.keys() "
        "if new.get(k, 0) != old.get(k, 0)}",
        "inventory_diff({'a': 3}, {'b': 2}) == {'a': -3, 'b': 2}\ninventory_diff({'a': 1}, {'a': 1}) == {}"),
    Bug("interpolate(lo, hi, ratio)", "Linearly interpolate from lo to hi after clamping ratio to [0,1].",
        "return lo + (hi - lo) * min(1, ratio)", "return lo + (hi - lo) * min(1, max(0, ratio))",
        "interpolate(10, 20, -1) == 10\ninterpolate(20, 10, .5) == 15"),
    Bug("transpose_rows(rows)", "Transpose ragged rows, filling missing cells with None.",
        "return [list(col) for col in zip(*rows)]",
        "return [[row[i] if i < len(row) else None for row in rows] "
        "for i in range(max(map(len, rows), default=0))]",
        "transpose_rows([[1], [2, 3]]) == [[1, 2], [None, 3]]\ntranspose_rows([]) == []"),
    Bug("flatten_paths(tree, prefix='')", "Flatten nested dictionaries into dotted leaf paths.",
        "out = {}\nfor key, value in tree.items():\n    path = prefix + key\n    "
        "if isinstance(value, dict):\n        out.update(flatten_paths(value, key + '.'))\n    "
        "else:\n        out[path] = value\nreturn out",
        "out = {}\nfor key, value in tree.items():\n    path = prefix + key\n    "
        "if isinstance(value, dict):\n        out.update(flatten_paths(value, path + '.'))\n    "
        "else:\n        out[path] = value\nreturn out",
        "flatten_paths({'a': {'b': {'c': 1}}}) == {'a.b.c': 1}\nflatten_paths({'x': None}) == {'x': None}"),
    Bug("median_value(values)", "Compute the median of unsorted numeric values, or None when empty.",
        "ordered = sorted(values)\nreturn ordered[len(ordered) // 2] if ordered else None",
        "ordered = sorted(values)\nn = len(ordered)\nreturn (ordered[(n - 1) // 2] + ordered[n // 2]) / 2 if n else None",
        "median_value([4, 2]) == 3\nmedian_value([]) is None\nmedian_value([3, 1, 5]) == 3"),
    Bug("walk_parents(parents, node)", "Collect parent chain including starting node, stopping before cycles.",
        "seen = []\nwhile node is not None:\n    seen.append(node)\n    node = parents.get(node)\nreturn seen",
        "seen = []\nwhile node is not None and node not in seen:\n    seen.append(node)\n    "
        "node = parents.get(node)\nreturn seen",
        "walk_parents({'a': 'b', 'b': 'a'}, 'a') == ['a', 'b']\nwalk_parents({}, 'a') == ['a']"),
    Bug("merge_options(defaults, overrides)", "Overlay supplied values onto defaults, skipping only None.",
        "return {**defaults, **{k: v for k, v in overrides.items() if v}}",
        "return {**defaults, **{k: v for k, v in overrides.items() if v is not None}}",
        "merge_options({'port': 80}, {'port': 0}) == {'port': 0}\n"
        "merge_options({'port': 80}, {'port': None}) == {'port': 80}"),
    Bug("histogram_edges(values, cutoff)", "Count observations below, equal to, and above the cutoff.",
        "return (sum(v <= cutoff for v in values), values.count(cutoff), sum(v > cutoff for v in values))",
        "return (sum(v < cutoff for v in values), values.count(cutoff), sum(v > cutoff for v in values))",
        "histogram_edges([0, 1, 1, 2], 1) == (1, 2, 1)\nhistogram_edges([], 1) == (0, 0, 0)"),
    Bug("roll_timestamp(hour, minute, delta)", "Return normalized clock hour and minute after adding signed minutes.",
        "return hour + (minute + delta) // 60, (minute + delta) % 60",
        "return (hour + (minute + delta) // 60) % 24, (minute + delta) % 60",
        "roll_timestamp(23, 50, 20) == (0, 10)\nroll_timestamp(0, 0, -1) == (23, 59)"),
    Bug("partition_votes(votes)", "Group ballots by voter, counting repeated ballots for each voter.",
        "return {voter: 1 for voter in votes}",
        "counts = {}\nfor voter in votes:\n    counts[voter] = counts.get(voter, 0) + 1\nreturn counts",
        "partition_votes(['a', 'b', 'a']) == {'a': 2, 'b': 1}\npartition_votes([]) == {}"),
    Bug("file_extension(path)", "Return lowercase suffix of the final POSIX component; ignore bare dotfiles.",
        "return path.rsplit('.', 1)[-1].lower() if '.' in path else ''",
        "leaf = path.rsplit('/', 1)[-1]\nreturn leaf.rsplit('.', 1)[-1].lower() if '.' in leaf[1:] else ''",
        "file_extension('dir.v2/readme') == ''\nfile_extension('/tmp/.env') == ''\nfile_extension('a.PY') == 'py'"),
    Bug("rotate_left(items, n)", "Rotate a list left by signed n positions, wrapping around.",
        "return items[n:] + items[:n]",
        "if not items:\n    return []\nn %= len(items)\nreturn items[n:] + items[:n]",
        "rotate_left([1, 2, 3], 4) == [2, 3, 1]\nrotate_left([], 8) == []"),
    Bug("distinct_records(records)", "Keep the first record for each id, in encounter order.",
        "return list({row['id']: row for row in records}.values())",
        "result = {}\nfor row in records:\n    result.setdefault(row['id'], row)\nreturn list(result.values())",
        "distinct_records([{'id': 1, 'v': 'a'}, {'id': 1, 'v': 'b'}]) == [{'id': 1, 'v': 'a'}]\n"
        "distinct_records([]) == []"),
    Bug("cartesian_grid(rows, cols)", "Return all (row, column) pairs in row-major order, including ragged lengths.",
        "return list(zip(rows, cols))", "return [(row, col) for row in rows for col in cols]",
        "cartesian_grid([1, 2], [3, 4]) == [(1, 3), (1, 4), (2, 3), (2, 4)]\ncartesian_grid([1], []) == []"),
    Bug("polygon_area(points)", "Return unsigned polygon area from its boundary vertices in order.",
        "return abs(sum(x * v - y * u for (x, y), (u, v) in zip(points, points[1:]))) / 2",
        "return abs(sum(x * v - y * u for (x, y), (u, v) in zip(points, points[1:] + points[:1]))) / 2",
        "polygon_area([(1, 1), (3, 1), (1, 3)]) == 2\npolygon_area([]) == 0"),
    Bug("populations(rows)", "Aggregate city populations by region from (region, count) rows.",
        "return dict(rows)",
        "out = {}\nfor region, count in rows:\n    out[region] = out.get(region, 0) + count\nreturn out",
        "populations([('east', 2), ('east', 4)]) == {'east': 6}\npopulations([('a', 0)]) == {'a': 0}"),
    Bug("record_field(record, key, default)", "Get the field or default, preserving explicit None.",
        "value = record.get(key)\nreturn default if value is None else value", "return record.get(key, default)",
        "record_field({'x': None}, 'x', 4) is None\nrecord_field({}, 'x', 4) == 4"),
    Bug("has_run(values, target, length)", "Detect a contiguous run of at least length target values; zero always exists.",
        "return values.count(target) >= length",
        "if length == 0:\n    return True\nrun = 0\nfor value in values:\n    "
        "run = run + 1 if value == target else 0\n    if run >= length:\n        return True\nreturn False",
        "not has_run([1, 0, 1], 1, 2)\nhas_run([], 1, 0)\nhas_run([0, 1, 1], 1, 2)"),
    Bug("json_port(payload)", "Return an integer port 1..65535 from a mapping without treating bool as int.",
        "port = payload.get('port')\nreturn port if isinstance(port, int) and 1 <= port <= 65535 else None",
        "port = payload.get('port')\nreturn port if type(port) is int and 1 <= port <= 65535 else None",
        "json_port({'port': True}) is None\njson_port({'port': 65535}) == 65535"),
    Bug("wallet_debit(balance, amount)", "Return the new balance if funded, including exact balance, else None.",
        "return balance - amount if balance > amount else None", "return balance - amount if balance >= amount else None",
        "wallet_debit(5, 5) == 0\nwallet_debit(5, 6) is None"),
    Bug("intersperse(values, separator)", "Put a separator between every pair of values without dropping falsy values.",
        "return [x for i, v in enumerate(values) for x in ([separator, v] if i else [v]) if x]",
        "return [x for i, v in enumerate(values) for x in ([separator, v] if i else [v])]",
        "intersperse([0, 2, None], '') == [0, '', 2, '', None]\nintersperse([], '-') == []"),
    Bug("bucket_index(value, width)", "Return the floor-based bucket index, including for negative offsets.",
        "return int(value / width)", "return value // width",
        "bucket_index(-1, 5) == -1\nbucket_index(9, 5) == 1"),
    Bug("replace_suffix(text, suffix, replacement)", "Replace one matching trailing suffix, including an empty suffix.",
        "return text[:-len(suffix)] + replacement if text.endswith(suffix) else text",
        "return text[:len(text) - len(suffix)] + replacement if text.endswith(suffix) else text",
        "replace_suffix('abc', '', '!') == 'abc!'\nreplace_suffix('suffix', 'fix', '-') == 'suf-'"),
    Bug("stable_intersection(first, second)", "Keep each matching element once in the order of the first sequence.",
        "return [x for x in first if x in second]",
        "return list(dict.fromkeys(x for x in first if x in second))",
        "stable_intersection([3, 1, 3, 2], [1, 3]) == [3, 1]\nstable_intersection([1], []) == []"),
    Bug("take_between(text, left, right)", "Return text after the first left marker and before the following right marker.",
        "return text[text.index(left) + len(left):text.index(right)]",
        "start = text.index(left) + len(left)\nreturn text[start:text.index(right, start)]",
        "take_between(']skip[abc]', '[', ']') == 'abc'\ntake_between('x<>', '<', '>') == ''"),
    Bug("encode_run(values)", "Run-length encode adjacent equal values into (value, count) pairs.",
        "return [(key, values.count(key)) for key in dict.fromkeys(values)]",
        "out = []\nfor value in values:\n    if out and out[-1][0] == value:\n        "
        "out[-1] = (value, out[-1][1] + 1)\n    else:\n        out.append((value, 1))\nreturn out",
        "encode_run('aaba') == [('a', 2), ('b', 1), ('a', 1)]\nencode_run([]) == []"),
    Bug("normalized_weights(weights)", "Divide nonnegative weights by their sum; all-zero inputs stay zero.",
        "return [weight / sum(weights) for weight in weights]",
        "total = sum(weights)\nreturn [weight / total if total else 0 for weight in weights]",
        "normalized_weights([0, 0]) == [0, 0]\nnormalized_weights([1, 3]) == [.25, .75]"),
    Bug("safe_ratio(num, den)", "Return division by a nonzero denominator, otherwise None.",
        "return num / den if den > 0 else None", "return num / den if den != 0 else None",
        "safe_ratio(6, -2) == -3\nsafe_ratio(5, 0) is None"),
    Bug("includes_day(first, next_day, query)", "Use a half-open date interval of integer day ordinals.",
        "return first <= query <= next_day", "return first <= query < next_day",
        "not includes_day(10, 12, 12)\nincludes_day(10, 12, 10)"),
    Bug("escaped_quotes(label)", "Quote a SQL string literal by doubling its internal single quotes.",
        """return "'" + label.replace("'", '"') + "'" """,
        """return "'" + label.replace("'", "''") + "'" """,
        """escaped_quotes("O'Neil") == "'O''Neil'"\nescaped_quotes('') == "''" """),
    Bug("allocate_matrix(height, width)", "Create an independent mutable zero row for each matrix row.",
        "return [[0] * width] * height", "return [[0] * width for _ in range(height)]",
        "matrix = allocate_matrix(2, 2)\nmatrix[0][0] = 9\nmatrix == [[9, 0], [0, 0]]\nallocate_matrix(0, 5) == []"),
    Bug("bytes_to_blocks(length, block_size)", "Report the padded byte size for a nonnegative length.",
        "return (length // block_size + 1) * block_size",
        "return ((length + block_size - 1) // block_size) * block_size",
        "bytes_to_blocks(8, 4) == 8\nbytes_to_blocks(9, 4) == 12\nbytes_to_blocks(0, 4) == 0"),
)

HELDOUT = (
    Bug("uncovered_slots(bookings, limit)", "Return free half-open spans within [0, limit), merging overlapping bookings.",
        "free = []\nend = 0\nfor start, stop in sorted(bookings):\n    if start > end:\n        "
        "free.append((end, start))\n    end = stop\nif end < limit:\n    free.append((end, limit))\nreturn free",
        "free = []\nend = 0\nfor start, stop in sorted(bookings):\n    if start > end:\n        "
        "free.append((end, start))\n    end = max(end, stop)\nif end < limit:\n    free.append((end, limit))\nreturn free",
        "uncovered_slots([(1, 8), (2, 3)], 10) == [(0, 1), (8, 10)]\nuncovered_slots([], 5) == [(0, 5)]"),
    Bug("retry_after(received_at, reset_at, maximum)", "Clamp time until reset to the inclusive interval [0, maximum].",
        "return min(maximum, reset_at - received_at)", "return max(0, min(maximum, reset_at - received_at))",
        "retry_after(8, 4, 3) == 0\nretry_after(4, 8, 3) == 3"),
    Bug("copy_preferences(prefs, theme)", "Return independent sections and change the display theme only in the copy.",
        "result = prefs.copy()\nresult['display']['theme'] = theme\nreturn result",
        "result = {name: dict(section) for name, section in prefs.items()}\n"
        "result['display']['theme'] = theme\nreturn result",
        "prefs = {'display': {'theme': 'day'}, 'audio': {'volume': 5}}\n"
        "result = copy_preferences(prefs, 'night')\nresult['display']['theme'] == 'night'\n"
        "result['audio'] is not prefs['audio']\nprefs['display']['theme'] == 'day'"),
    Bug("cache_read(cache, key)", "Read an ordered dict cache entry and move a hit to the newest position.",
        "return cache.get(key)",
        "if key not in cache:\n    return None\nvalue = cache.pop(key)\ncache[key] = value\nreturn value",
        "cache = {'red': None, 'blue': 2}\ncache_read(cache, 'red') is None\n"
        "list(cache) == ['blue', 'red']\ncache_read(cache, 'missing') is None"),
    Bug("split_assignment(line)", "Split a setting at its first equals sign and trim only surrounding whitespace.",
        "key, value = line.split('=')\nreturn key.strip(), value.strip()",
        "key, value = line.split('=', 1)\nreturn key.strip(), value.strip()",
        "split_assignment(' url = x=y ') == ('url', 'x=y')\nsplit_assignment(' a= ') == ('a', '')"),
    Bug("schema_quantity(value)", "Accept nonnegative decimal integers or digit-only ASCII strings, rejecting bools.",
        "if isinstance(value, int) or isinstance(value, str) and value.isdigit():\n    "
        "return int(value) if int(value) >= 0 else None\nreturn None",
        "if type(value) is int:\n    return value if value >= 0 else None\n"
        "if isinstance(value, str) and value.isascii() and value.isdecimal():\n    return int(value)\nreturn None",
        "schema_quantity(False) is None\nschema_quantity('²') is None\nschema_quantity('007') == 7"),
    Bug("advance_cursor(rows, cursor, step)", "Wrap the cursor by a signed step, or return None if rows is empty.",
        "return (cursor + step) % len(rows)", "return (cursor + step) % len(rows) if rows else None",
        "advance_cursor([], 5, 4) is None\nadvance_cursor(['a', 'b'], 0, -1) == 1"),
    Bug("mean_duration(samples)", "Average recorded durations ignoring None, including valid zero durations.",
        "valid = [sample for sample in samples if sample]\nreturn sum(valid) / len(valid) if valid else None",
        "valid = [sample for sample in samples if sample is not None]\n"
        "return sum(valid) / len(valid) if valid else None",
        "mean_duration([None, 0, 6]) == 3\nmean_duration([None]) is None"),
    Bug("edit_distance_one(left, right)", "Check for at most one substitution between strings of equal length.",
        "return sum(a != b for a, b in zip(left, right)) <= 1",
        "return len(left) == len(right) and sum(a != b for a, b in zip(left, right)) <= 1",
        "not edit_distance_one('a', 'ab')\nedit_distance_one('cat', 'car')\nnot edit_distance_one('cat', 'bar')"),
    Bug("percentage_change(old, new)", "Calculate signed percentage change by magnitude of old; None if old is zero.",
        "return (new - old) * 100 / old if old else None",
        "return (new - old) * 100 / abs(old) if old else None",
        "percentage_change(-20, -10) == 50\npercentage_change(0, 3) is None"),
    Bug("path_is_under(path, root)", "Check POSIX path component boundaries for normalized absolute paths.",
        "return path.startswith(root)", "return path == root or path.startswith(root.rstrip('/') + '/')",
        "not path_is_under('/var/backups', '/var/back')\npath_is_under('/var/back/x', '/var/back')\npath_is_under('/x', '/')"),
    Bug("latest_reading(readings)", "Return the value with the largest timestamp, keeping the last in a tie.",
        "return max(readings, key=lambda row: row[0])[1] if readings else None",
        "return max(reversed(readings), key=lambda row: row[0])[1] if readings else None",
        "latest_reading([(3, 'a'), (1, 'b'), (3, 'c')]) == 'c'\nlatest_reading([]) is None"),
    Bug("signed_remainder(value, modulus)", "Return the remainder with the sign of value for a positive modulus.",
        "return value % modulus", "return -(abs(value) % modulus) if value < 0 else value % modulus",
        "signed_remainder(-13, 5) == -3\nsigned_remainder(13, 5) == 3"),
    Bug("strict_pairs(keys, values)", "Create a dictionary from aligned sequences or raise ValueError on a length mismatch.",
        "return dict(zip(keys, values))", "return dict(zip(keys, values, strict=True))",
        "strict_pairs(['a'], [9]) == {'a': 9}\nraises(ValueError, strict_pairs, ['a', 'b'], [9])"),
    Bug("drop_comments(lines)", "Remove blank lines and lines whose first nonwhitespace character is #.",
        "return [line for line in lines if line and not line.startswith('#')]",
        "return [line for line in lines if line.strip() and not line.lstrip().startswith('#')]",
        "drop_comments(['  # hi', '  ', 'v # keep', '  v']) == ['v # keep', '  v']\ndrop_comments([]) == []"),
    Bug("overlap_minutes(a, b)", "Return the nonnegative overlap length of two half-open minute ranges.",
        "return min(a[1], b[1]) - max(a[0], b[0])",
        "return max(0, min(a[1], b[1]) - max(a[0], b[0]))",
        "overlap_minutes((0, 1), (4, 6)) == 0\noverlap_minutes((5, 10), (6, 9)) == 3"),
    Bug("query_parameter(url, key)", "Return the last matching raw query value, excluding the URL fragment.",
        "query = url.partition('?')[2]\nreturn dict(pair.split('=', 1) for pair in query.split('&') if '=' in pair).get(key)",
        "query = url.partition('#')[0].partition('?')[2]\n"
        "return dict(pair.split('=', 1) for pair in query.split('&') if '=' in pair).get(key)",
        "query_parameter('/p?a=1&a=2#frag', 'a') == '2'\nquery_parameter('/p#frag?a=1', 'a') is None"),
    Bug("unescape_table(text)", "Decode backslash-t, backslash-n and doubled backslashes in a TSV field.",
        r"return text.replace('\\t', '\t').replace('\\n', '\n').replace('\\\\', '\\')",
        "import re\n" r"return re.sub(r'\\([tn\\])', lambda m: {'t': '\t', 'n': '\n', '\\': '\\'}[m[1]], text)",
        r"unescape_table(r'\\t') == r'\t'" "\n" r"unescape_table(r'a\tb\n') == 'a\tb\n'"),
    Bug("index_siblings(people)", "Map each team to an independent list of members in input order.",
        "teams = dict.fromkeys((team for _, team in people), [])\n"
        "for name, team in people:\n    teams[team].append(name)\nreturn teams",
        "teams = {}\nfor name, team in people:\n    teams.setdefault(team, []).append(name)\nreturn teams",
        "index_siblings([('Dee', 'x'), ('Mel', 'y'), ('Rae', 'x')]) == {'x': ['Dee', 'Rae'], 'y': ['Mel']}\n"
        "index_siblings([]) == {}"),
    Bug("alphabetical_search(ordered, query)", "Return the first index of query in a sorted list or -1 on a miss.",
        "from bisect import bisect_right\ni = bisect_right(ordered, query) - 1\nreturn i",
        "from bisect import bisect_left\ni = bisect_left(ordered, query)\n"
        "return i if i < len(ordered) and ordered[i] == query else -1",
        "alphabetical_search(['a', 'b', 'b'], 'b') == 1\nalphabetical_search(['a', 'c'], 'b') == -1"),
    Bug("ipv4_octets(address)", "Return a tuple of four decimal octets or None for malformed address text.",
        "fields = address.split('.')\nreturn tuple(map(int, fields)) if len(fields) == 4 else None",
        "fields = address.split('.')\nif len(fields) != 4 or any(not f.isascii() or not f.isdecimal() "
        "or len(f) > 3 or int(f) > 255 for f in fields):\n    return None\nreturn tuple(map(int, fields))",
        "ipv4_octets('10.0.0.256') is None\nipv4_octets('1.x.3.4') is None\nipv4_octets('1.2.3.255') == (1, 2, 3, 255)"),
    Bug("prefix_balanced(markers)", "Validate a string of parentheses, rejecting negative prefix depth.",
        "return markers.count('(') == markers.count(')')",
        "depth = 0\nfor marker in markers:\n    depth += 1 if marker == '(' else -1\n    "
        "if depth < 0:\n        return False\nreturn depth == 0",
        "not prefix_balanced(')(')\nprefix_balanced('()(())')\nprefix_balanced('')"),
    Bug("reserve_stock(stock, orders)", "Return remaining stock. Ignore an order when its requested quantity is unavailable.",
        "left = dict(stock)\nfor sku, qty in orders:\n    left[sku] = max(left.get(sku, 0) - qty, 0)\nreturn left",
        "left = dict(stock)\nfor sku, qty in orders:\n    if sku in left and left[sku] >= qty:\n        "
        "left[sku] -= qty\nreturn left",
        "reserve_stock({'p': 4}, [('p', 9), ('p', 2), ('q', 1)]) == {'p': 2}\nreserve_stock({}, []) == {}"),
    Bug("bounded_slice(sequence, offset, limit)", "Take up to limit items starting at an offset clamped to zero.",
        "return sequence[max(0, offset):offset + limit]",
        "start = max(0, offset)\nreturn sequence[start:start + limit]",
        "bounded_slice('abcd', -2, 3) == 'abc'\nbounded_slice('ab', 1, 8) == 'b'"),
)


def apply_diff(source, patch):
    """Apply one exact unified diff in memory, with no filesystem paths."""
    old = source.splitlines()
    lines = patch.splitlines()
    if lines and lines[0].startswith("diff --git "):
        lines = lines[1:]
        if lines and lines[0].startswith("index "):
            lines = lines[1:]
    if lines and lines[0].startswith("--- "):
        if len(lines) < 3 or not lines[1].startswith("+++ "):
            raise ValueError("incomplete diff headers")
        lines = lines[2:]
    header = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: .*)?")
    result = []
    pos = cursor = 0
    if not lines:
        raise ValueError("missing diff hunks")
    while pos < len(lines):
        match = header.fullmatch(lines[pos])
        if not match:
            raise ValueError("expected a hunk header")
        old_start, old_n, new_start, new_n = (int(value) if value is not None else 1
                                              for value in match.groups())
        start = old_start - bool(old_n)
        dest = new_start - bool(new_n)
        if not cursor <= start <= len(old):
            raise ValueError("invalid source offset")
        result.extend(old[cursor:start])
        if dest != len(result):
            raise ValueError("invalid destination offset")
        cursor, pos = start, pos + 1
        removed = added = 0
        while pos < len(lines) and not lines[pos].startswith("@@ "):
            line = lines[pos]
            pos += 1
            if line == r"\ No newline at end of file":
                continue
            marker, content = line[:1], line[1:]
            if marker not in (" ", "-", "+"):
                raise ValueError("invalid hunk line")
            if marker != "+":
                if cursor >= len(old) or old[cursor] != content:
                    raise ValueError("diff does not match the buggy source")
                cursor += 1
                removed += 1
            if marker != "-":
                result.append(content)
                added += 1
        if (old_n, new_n) != (removed, added):
            raise ValueError("diff hunk length mismatch")
    return "\n".join(result + old[cursor:]) + "\n"


FENCE = re.compile(r"^\s*```(?:python|py|diff|patch)\s*\n(.*?)^`{3}[ \t]*$",
                   flags=re.MULTILINE | re.DOTALL | re.IGNORECASE)
SAFE_MODULES = {
    "bisect": "bisect bisect_left bisect_right insort insort_left insort_right",
    "collections": "Counter OrderedDict defaultdict deque namedtuple",
    "decimal": "Decimal InvalidOperation ROUND_HALF_UP ROUND_HALF_EVEN ROUND_FLOOR ROUND_CEILING",
    "functools": "cache lru_cache partial reduce",
    "heapq": "heapify heappop heappush heappushpop heapreplace merge nlargest nsmallest",
    "itertools": "accumulate chain combinations compress count cycle dropwhile groupby islice pairwise "
                 "permutations product repeat starmap takewhile zip_longest",
    "json": "JSONDecodeError dumps loads",
    "math": "ceil copysign fabs factorial floor fsum gcd inf isclose isfinite isnan lcm log log2 pi prod sqrt trunc",
    "operator": "add itemgetter mul sub",
    "re": "ASCII DOTALL IGNORECASE MULTILINE compile escape findall finditer fullmatch match search split sub subn",
    "statistics": "mean median fmean stdev",
    "string": "ascii_letters ascii_lowercase ascii_uppercase digits hexdigits punctuation whitespace",
    "typing": "Any Dict Iterable List Mapping Optional Sequence Tuple Union",
}
REFLECTIVE_ATTRIBUTES = {
    "f_back", "f_builtins", "f_globals", "f_locals", "gi_frame", "ag_frame", "cr_frame", "tb_frame", "mro",
}


def extracted_source(bug, answer):
    body = answer.rsplit("</think>", 1)[-1].strip()
    if "<think>" in body or len(body) > 24_000:
        raise ValueError("unfinished reasoning or oversized answer")
    matches = FENCE.findall(body)
    if len(matches) != 1:
        raise ValueError("expected exactly one fenced patch or function")
    payload = dedent(matches[0]).strip("\n")
    if payload.startswith(("diff --git ", "--- ", "@@ ")):
        return apply_diff(bug.source(), payload)
    return payload + "\n"


def validate_candidate(source, name):
    """Limit generated code to pure function exercises and a small stdlib allowlist."""
    tree = ast.parse(source)
    if not any(isinstance(node, ast.FunctionDef) and node.name == name for node in tree.body):
        raise ValueError("patched function is missing")
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)):
            if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)):
                raise ValueError("unexpected module-level code")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("private name")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in REFLECTIVE_ATTRIBUTES):
            raise ValueError("private or reflective attribute")
        if isinstance(node, ast.Import) and any(alias.name not in SAFE_MODULES for alias in node.names):
            raise ValueError("unsupported import")
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in SAFE_MODULES
                or any(alias.name not in SAFE_MODULES[node.module].split() for alias in node.names)):
            raise ValueError("unsupported import")
        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef)):
            raise ValueError("unsupported definition")


VERIFIER = r"""
import ast
import builtins
import importlib
import json
import resource
import sys
from types import SimpleNamespace

source, tests, module_names = json.load(sys.stdin)
modules = {}
for name, exports in module_names.items():
    module = importlib.import_module(name)
    modules[name] = SimpleNamespace(**{key: getattr(module, key) for key in exports.split()})
resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules:
        raise ImportError(name)
    return modules[name]

def audit(event, args):
    if event.startswith(('os.', 'subprocess.', 'socket.', 'ctypes.', 'shutil.')) or event in (
        'open', 'import', 'sys.settrace', 'sys.setprofile', 'sys.addaudithook',
    ):
        raise PermissionError(event)

def raises(error, function, *args):
    try:
        function(*args)
    except error:
        return True
    return False

safe = {name: getattr(builtins, name) for name in (
    'abs', 'all', 'any', 'bool', 'bytes', 'callable', 'chr', 'dict', 'divmod',
    'enumerate', 'filter', 'float', 'frozenset', 'int', 'isinstance', 'iter', 'len', 'list',
    'map', 'max', 'min', 'next', 'ord', 'pow', 'range', 'repr', 'reversed', 'round', 'set',
    'slice', 'sorted', 'str', 'sum', 'tuple', 'type', 'zip', 'Exception', 'OverflowError',
    'ValueError', 'TypeError', 'IndexError', 'KeyError', 'ZeroDivisionError', 'AssertionError',
)}
safe['__import__'] = restricted_import
namespace = {'__builtins__': safe, '__name__': 'solution', 'raises': raises}
candidate = compile(source, 'solution.py', 'exec', dont_inherit=True)
checks = []
for number, line in enumerate(tests.splitlines(), 1):
    tree = ast.parse(line)
    statement = tree.body[0]
    if isinstance(statement, ast.Expr):
        tree.body[0] = ast.copy_location(ast.Assert(test=statement.value), statement)
    checks.append((number, compile(ast.fix_missing_locations(tree), 'tests.py', 'exec')))
sys.addaudithook(audit)
try:
    exec(candidate, namespace)
except BaseException:
    print('0')
    sys.exit(1)
for number, check in checks:
    try:
        exec(check, namespace)
    except BaseException:
        print(number)
        sys.exit(1)
print("passed")
"""


def execute_tests(bug, source):
    """Execute generated source under isolated Python and trusted, executable assertions."""
    try:
        if len(source) > 24_000:
            raise ValueError("oversized source")
        validate_candidate(source, bug.name)
    except (SyntaxError, ValueError, RecursionError):
        return {"passed": False, "reason": "invalid_source"}
    with tempfile.TemporaryDirectory() as work:
        try:
            completed = subprocess.run(
                [shutil.which("python3") or "python3", "-I", "-B", "-c", VERIFIER], cwd=work, env={"PATH": os.defpath},
                input=json.dumps([source, bug.tests, SAFE_MODULES]), text=True,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=TEST_TIMEOUT, check=False)
        except subprocess.TimeoutExpired:
            return {"passed": False, "reason": "timeout"}
    if completed.returncode == 0 and completed.stdout.strip() == "passed":
        return {"passed": True, "reason": "tests_passed"}
    index = completed.stdout.strip()
    if completed.returncode == 1 and index.isdecimal():
        return {"passed": False, "reason": "test_failure", "failed_line": int(index)}
    return {"passed": False, "reason": "execution_error"}


def verify_answer(bug, text, truncated=False):
    if truncated:
        return {"passed": False, "reason": "truncated"}
    try:
        source = extracted_source(bug, text)
    except ValueError:
        return {"passed": False, "reason": "invalid_patch"}
    return execute_tests(bug, source)


def fenced(text):
    return f"```python\n{text.rstrip()}\n```"


def load_heldout(path):
    if path is None:
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("extra held-out entries must be JSON objects")
            text = row.get("text", row.get("prompt"))
            if not isinstance(text, str) or not text.strip():
                raise ValueError("extra held-out entries require nonempty text or prompt")
            suite = row.get("suite") or "T4:holdout"
            if not isinstance(suite, str):
                raise ValueError("extra held-out suite names must be strings")
            prefix = "Repair this Python function. "
            if text.startswith(prefix) and "\nReturn a complete patched function" in text:
                contract = text.removeprefix(prefix).splitlines()[0]
                blocks = FENCE.findall(text)
                if blocks:
                    text = contract + "\n" + blocks[0]
            rows.append({"text": text, "suite": suite})
    return rows


def replay_items():
    rows = []
    for i, label in enumerate(("granite", "willow", "amber", "moss", "tulip", "slate", "birch", "lilac")):
        words = [label, "violet", "ash"]
        rows.append({"suite": "instruction", "id": f"replay-instruction-{i}",
                     "text": f"Sort these words alphabetically and output only the comma-separated list: {', '.join(words)}.",
                     "response": ",".join(sorted(words))})
        data = {"name": ("schedule", "find_record", "update_status", "get_weather")[i % 4],
                "arguments": {"query": label, "count": i + 2}}
        rows.append({"suite": "tool_calling", "id": f"replay-tool-{i}",
                     "text": f"Call {data['name']} with query {label} and count {i + 2}. "
                     'Output only <tool_call>{"name":"TOOL","arguments":{"query":"QUERY","count":NUMBER}}</tool_call>.',
                     "response": f"<tool_call>{json.dumps(data, separators=(',', ':'))}</tool_call>"})
    return rows


def prepare_data(extra=None, *, dry=False):
    if len({bug.name for bug in TRAIN + HELDOUT}) != len(TRAIN) + len(HELDOUT):
        raise ValueError("bug identifiers must be unique across splits")
    replay = replay_items()
    guards = reference.guard_items()
    # Screen content without the common response-format boilerplate.
    held = [{"text": bug.contract + "\n" + bug.source(), "suite": "pilot-heldout"} for bug in HELDOUT]
    held += [{"text": row["text"], "suite": "pilot-guards"} for row in guards]
    held += load_heldout(extra)
    train = {bug.name: bug for bug in TRAIN}
    rows = [{"id": bug.name, "text": bug.contract + "\n" + bug.source(), "source": "pilot-train"}
            for bug in TRAIN]
    rows.extend({"id": row["id"], "text": row["text"], "source": "pilot-replay"} for row in replay)
    suites = {row["suite"] for row in held} | {"T4:dev", "T4:holdout"}
    decontam = p12.run_four_stage_decontamination(rows, held, heldout_suites=suites)
    kept = set(decontam.receipt["retained_ids"])
    train = [bug for key, bug in train.items() if key in kept]
    replay = {suite: [row for row in replay if row["suite"] == suite and row["id"] in kept]
              for suite in p12.GUARD_SUITES}
    if not train or not all(replay.values()):
        raise ValueError("decontamination emptied a required training stream")
    checks = {}
    for bug in (train[:4] + list(HELDOUT[:2]) if dry else train + list(HELDOUT)):
        bad = execute_tests(bug, bug.source())
        fixed = verify_answer(bug, fenced(bug.patch))
        if bad["passed"] or bad["reason"] not in ("test_failure", "timeout") or not fixed["passed"]:
            raise ValueError(f"fixture verification failed for {bug.name}: buggy={bad}, fixed={fixed}")
        checks[bug.name] = bad
    return train, replay, guards, decontam.receipt, checks


def teacher_text(bug, failure):
    index = failure.get("failed_line", 0)
    context = bug.tests.splitlines()[index - 1] if index else failure["reason"]
    return (f"{bug.prompt}\nPrivate verifier feedback from the original function: {context}\n"
            f"Verified reference diff:\n{fenced(bug.patch)}")


def projection_shapes(layers=LAYER_TYPES, *, miniature=False):
    """GGUF names and (input, output) sizes for the pinned Q8_0 text trunk."""
    hidden, mlp, q, kv, output = (8, 12, 12, 4, 6) if miniature else (5120, 17408, 12288, 1024, 6144)
    attention = {"attn_q": (hidden, q), "attn_k": (hidden, kv),
                 "attn_v": (hidden, kv), "attn_output": (output, hidden)}
    feedforward = {"ffn_gate": (hidden, mlp), "ffn_up": (hidden, mlp), "ffn_down": (mlp, hidden)}
    return {f"blk.{i}.{name}.weight": shape for i, layer in enumerate(layers)
            for name, shape in (feedforward | attention if layer == "full_attention" else feedforward).items()}


PARAMETER = re.compile(r"(?:.*\.)?layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])"
                       r"(?:\.default)?\.weight")


def mapped_parameters(state, shapes):
    result = {}
    rank = p12.UNIFORM_RANK
    for key, tensor in state.items():
        match = PARAMETER.fullmatch(key)
        if match is None:
            raise ValueError(f"unrecognized LoRA tensor {key}")
        layer, group, target, suffix = match.groups()
        stem = TARGETS.get(target, "")
        name = f"blk.{layer}.{stem}.weight"
        if name not in shapes or group != ("mlp" if stem.startswith("ffn_") else "self_attn"):
            raise ValueError(f"unsupported projection {key}")
        width_in, width_out = shapes[name]
        expected = (rank, width_in) if suffix == "A" else (width_out, rank)
        field = f"{name}.lora_{suffix.lower()}"
        if field in result or tuple(tensor.shape) != expected:
            raise ValueError(f"duplicate or invalid shape for {key}, expected {expected}")
        result[field] = tensor
    if result.keys() != {f"{name}.lora_{suffix}" for name in shapes for suffix in "ab"}:
        raise ValueError("incomplete Qwen3.8 LoRA tensor set")
    return result


def write_gguf(path, state, shapes):
    import gguf
    import numpy as np

    mapped = mapped_parameters(state, shapes)
    arrays = {name: np.ascontiguousarray(tensor.detach().cpu().float().numpy())
              for name, tensor in mapped.items()}
    if not all(np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("nonfinite adapter tensor")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"general.architecture": "qwen35", "general.type": "adapter",
                "adapter.type": "lora", "adapter.lora.alpha": float(p12.UNIFORM_ALPHA)}
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        writer = gguf.GGUFWriter(staged, metadata["general.architecture"])
        writer.add_type(metadata["general.type"])
        writer.add_string("adapter.type", metadata["adapter.type"])
        writer.add_float32("adapter.lora.alpha", metadata["adapter.lora.alpha"])
        for name, array in sorted(arrays.items()):
            writer.add_tensor(name, array)
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        reader = gguf.GGUFReader(staged)
        version = int(reader.fields["GGUF.version"].parts[-1][0])
        if version != 3 or any(reader.fields[key].contents() != value for key, value in metadata.items()):
            raise ValueError("GGUF v3 adapter metadata mismatch")
        if {tensor.name for tensor in reader.tensors} != arrays.keys() or any(
            t.tensor_type != gguf.GGMLQuantizationType.F32 or not np.array_equal(t.data, arrays[t.name])
            for t in reader.tensors
        ):
            raise ValueError("GGUF adapter tensor readback mismatch")
        checksum = common.sha256_file(staged)
        with common.atomic_file(path) as output, staged.open("rb") as source:
            shutil.copyfileobj(source, output)
    if common.sha256_file(path) != checksum:
        raise ValueError("published adapter checksum mismatch")
    return {"sha256": checksum, "version": version, "tensors": len(arrays), "dtype": "F32", **metadata}


def forward_kl(student_logits, base_logits):
    lp = base_logits.detach().float().log_softmax(-1)
    lq = student_logits.float().log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def chunked_loss(head, student, teacher, objective, *, grad, chunk_size=LOGIT_CHUNK):
    """Keep only completion-aligned hidden states across checkpointed lm_head chunks."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if student.shape != teacher.shape or not len(student):
        raise ValueError("completion-aligned hidden states must have the same nonzero shape")

    def project(current, reference_hidden):
        with torch.no_grad():
            target = head(reference_hidden)
        return objective(head(current), target).sum()

    losses = []
    for start in range(0, len(student), chunk_size):
        batch = slice(start, start + chunk_size)
        if grad:
            losses.append(checkpoint(project, student[batch], teacher[batch], use_reentrant=False))
        else:
            losses.append(project(student[batch], teacher[batch]))
    return sum(losses) / len(student)


def validate_config(config, api=None):
    revision = getattr(config, "_commit_hash", None)
    if revision is None:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        revision = api.model_info(MODEL, revision=REVISION).sha
    text_config = config.text_config
    if (revision != REVISION or config.model_type != "qwen3_5"
            or tuple(config.architectures or ()) != (ARCHITECTURE,)
            or text_config.hidden_size != 5120 or text_config.num_hidden_layers != 64
            or tuple(text_config.layer_types) != LAYER_TYPES):
        raise ValueError("loaded model does not match the pinned Qwen3.8-27B text architecture")


def load_pinned_model(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    validate_config(config)
    placement = {"": 0}
    # Transformers versions that lack a text-only mapping need the multimodal loader.
    mm_placement = {"model.visual": "cpu", "model.language_model": 0, "lm_head": 0}
    options = dict(config=config, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa",
                   output_loading_info=True)
    try:
        model, loading = AutoModelForCausalLM.from_pretrained(MODEL, device_map=placement, **options)
    except ValueError:
        model, loading = AutoModelForImageTextToText.from_pretrained(
            MODEL, device_map=mm_placement if args.skip_vision else placement, **options)
    missing = [key for key in loading["missing_keys"] if not key.startswith("model.visual.")]
    if missing or loading["mismatched_keys"] or loading["error_msgs"]:
        raise ValueError(f"incomplete pinned weight load: missing={missing}, mismatched={loading['mismatched_keys']}")
    visual = getattr(model.model, "visual", None)
    if args.skip_vision and visual is not None:
        # Accelerate CPU offload can leave meta parameters backed by CPU tensors.
        if any(parameter.device.type == "cuda" for parameter in visual.parameters()):
            visual.to("cpu")
        if any(parameter.device.type not in ("cpu", "meta") for parameter in visual.parameters()):
            raise ValueError("vision weights must reside on CPU")
    if any(p.dtype != torch.bfloat16 for p in model.parameters() if p.is_floating_point()):
        raise ValueError("the base must use BF16 weights")
    return model


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
PARITY_GPU_TOLERANCE = 1e-5


def deterministic_attention(enabled):
    """Force the deterministic MATH SDPA kernel (FlashAttention backward is non-deterministic)."""
    import contextlib

    if not enabled:
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return contextlib.nullcontext()
    return sdpa_kernel(SDPBackend.MATH)


def weight_divergence(left, right):
    """Return (max_abs_diff, tensor_name) between two checkpoint weight dicts."""
    worst, name = 0.0, None
    for key in left:
        diff = float((left[key].double() - right[key].double()).abs().max())
        if diff != diff or diff > worst:
            worst, name = diff, key
    return worst, name


def resume_parity(continuous, resumed, *, cuda):
    """Exact signature match, or (CUDA only) weights within PARITY_GPU_TOLERANCE."""
    exact = reference.state_signature(continuous) == reference.state_signature(resumed)
    diff, name = weight_divergence(continuous["weights"], resumed["weights"])
    passed = exact or (cuda and diff <= PARITY_GPU_TOLERANCE)
    return {"passed": passed, "exact_hash_match": exact, "max_abs_diff": diff, "max_abs_diff_tensor": name}


def configure_torch(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    return torch


def chat_prompt(tokenizer, text):
    return reference.chat_tokens(tokenizer, text, guard=True)


def decode_completion(tokenizer, prompt, tokens, ended, stop_ids):
    decoded = tokenizer.decode(tokens[:-1] if ended and tokens and tokens[-1] in stop_ids else tokens,
                               skip_special_tokens=False)
    return reference.restore_think_prefix(tokenizer, decoded, prompt)


class TorchPilot:
    def __init__(self, args):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoTokenizer

        self.args = args
        self.torch = configure_torch(args.seed)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.inner = load_pinned_model(args)
        self.text = getattr(self.inner.model, "language_model", self.inner.model)
        self.head = self.inner.get_output_embeddings()
        self.text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        spec = p12.build_lora_spec(len(LAYER_TYPES))
        self.model = get_peft_model(self.inner, LoraConfig(
            r=spec["r"], lora_alpha=spec["lora_alpha"], target_modules=spec["target_modules"],
            lora_dropout=0., bias="none", task_type="CAUSAL_LM"))
        self.params = {key: p for key, p in self.model.named_parameters() if p.requires_grad}
        mapped_parameters(self.params, projection_shapes())
        if any(p.dtype != self.torch.float32 or p.device.type != "cuda" for p in self.params.values()):
            raise ValueError("expected FP32 CUDA LoRA parameters")
        eos = self.inner.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos or ())
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = self.tokenizer.eos_token_id
        if not self.eos or self.pad is None:
            raise ValueError("missing Qwen EOS or pad configuration")

    def new_optimizer(self):
        self.optimizer = self.torch.optim.AdamW(self.params.values(), lr=self.args.learning_rate, weight_decay=0.)
        self.scheduler = self.torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: min(1., (step + 1) / 3))

    def prompt(self, text):
        return chat_prompt(self.tokenizer, text)

    def reply(self, answer):
        return [*self.tokenizer.encode(answer, add_special_tokens=False), self.eos[0]]

    def generate(self, arm, prompts, draws, seed, max_new):
        from transformers import GenerationConfig

        torch = self.torch
        self.model.eval()
        config = GenerationConfig(do_sample=True, temperature=.7, top_p=.95, top_k=0, use_cache=True,
                                  num_return_sequences=draws, max_new_tokens=max_new, eos_token_id=self.eos,
                                  pad_token_id=self.pad)
        output = []
        with torch.no_grad(), self.model.disable_adapter() if arm == BASE else nullcontext():
            for i, prompt in enumerate(prompts):
                torch.manual_seed(seed + i)
                ids = torch.tensor([prompt], device="cuda")
                sequences = self.model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=config)
                results = []
                for tokens in sequences[:, len(prompt):].tolist():
                    end = next((j + 1 for j, token in enumerate(tokens) if token in self.eos), None)
                    tokens = tokens[:end]
                    results.append({"tokens": tokens, "truncated": end is None,
                                    "text": decode_completion(self.tokenizer, prompt, tokens, end is not None, self.eos)})
                if len(results) != draws:
                    raise RuntimeError("incomplete PyTorch generation")
                output.append(results)
        return output

    def hidden(self, prompt, response):
        # The frozen and trainable paths both bypass the full-sequence vocabulary head.
        ids = self.torch.tensor([prompt + response[:-1]], device="cuda")
        return self.text(input_ids=ids, use_cache=False).last_hidden_state[0, len(prompt) - 1:]

    def sequence_loss(self, prompt, teacher_prompt, response, objective, *, grad):
        self.model.eval()
        with self.torch.no_grad(), self.model.disable_adapter():
            teacher = self.hidden(teacher_prompt, response)
        self.model.train(grad)
        with self.torch.set_grad_enabled(grad):
            student = self.hidden(prompt, response)
            return chunked_loss(self.head, student, teacher, objective, grad=grad)

    def advance(self, step, train, replay, checks, *, smoke):
        bug = train[step % len(train)]
        prompt = self.prompt(bug.prompt)
        feedback = self.prompt(teacher_text(bug, checks[bug.name]))
        if smoke:
            # The frozen completion makes the 20/10 test independent of decoding kernels.
            response = self.reply("</think>\n" + fenced(bug.source(True)))
        else:
            response = self.generate(STACK, [prompt], 1, self.args.seed * 100003 + step,
                                     self.args.train_max_new_tokens)[0][0]["tokens"]
        self.torch.manual_seed(self.args.seed + step)
        self.torch.cuda.manual_seed_all(self.args.seed + step)
        self.optimizer.zero_grad(set_to_none=True)
        rows = [{"prompt_ids": prompt, "response_ids": response}]
        anchors = []
        with deterministic_attention(smoke):
            loss = self.sequence_loss(prompt, feedback, response, common.sdpo_jsd, grad=True)
            loss.backward()
            for items in replay.values():
                item = items[step % len(items)]
                context = self.prompt(item["text"])
                target = self.reply("</think>\n" + item["response"])
                anchor = self.sequence_loss(context, context, target, forward_kl, grad=True)
                (anchor * (self.args.kl_anchor_weight / len(replay))).backward()
                anchors.append(float(anchor.detach()))
                rows.append({"prompt_ids": context, "response_ids": target})
        norm = self.torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        mean_kl = statistics.fmean(anchors)
        budget = len(response) if smoke else self.args.train_max_new_tokens
        budget += sum(len(row["response_ids"]) for row in rows[1:])
        tokens = p12.token_budget_report(rows, budget)
        if not tokens["within_budget"]:
            raise RuntimeError("assistant-only token budget exceeded")
        return {"jsd": float(loss.detach()), "anchor_kl": mean_kl, "grad_norm": float(norm),
                "loss": float(loss.detach()) + self.args.kl_anchor_weight * mean_kl,
                "tokens": tokens}


class DryPilot:
    """A tiny trainable low-rank head using the real loss and checkpoint formats."""
    def __init__(self, args):
        self.args = args
        self.torch = torch = configure_torch(args.seed)
        generator = torch.Generator().manual_seed(args.seed)
        self.shapes = projection_shapes(LAYER_TYPES[:4], miniature=True)
        suffixes = {value: key for key, value in TARGETS.items()}
        self.params = {}
        for name, (width_in, width_out) in self.shapes.items():
            _, layer, stem, _ = name.split(".")
            group = "mlp" if stem.startswith("ffn_") else "self_attn"
            prefix = f"model.layers.{layer}.{group}.{suffixes[stem]}.lora_"
            self.params[prefix + "A.weight"] = torch.nn.Parameter(
                .1 * torch.randn(p12.UNIFORM_RANK, width_in, generator=generator))
            self.params[prefix + "B.weight"] = torch.nn.Parameter(torch.zeros(width_out, p12.UNIFORM_RANK))
        self.a, self.b = list(self.params.values())[:2]
        self.features = torch.randn(4, self.a.shape[1], generator=generator)
        self.head = torch.nn.Linear(self.b.shape[0], 19, bias=False).requires_grad_(False)
        self.reference = self.features @ self.a.detach().T @ torch.randn(
            p12.UNIFORM_RANK, self.b.shape[0], generator=generator) * .1

    new_optimizer = TorchPilot.new_optimizer

    def advance(self, step, train, replay, checks, *, smoke):
        del train, replay, checks, smoke
        self.optimizer.zero_grad(set_to_none=True)
        features = self.features.roll(step % len(self.features), dims=0)
        current = features @ self.a.T @ self.b.T
        jsd = chunked_loss(self.head, current, self.reference, common.sdpo_jsd, grad=True, chunk_size=2)
        anchor = chunked_loss(self.head, current, self.torch.zeros_like(current), forward_kl, grad=True, chunk_size=2)
        loss = jsd + self.args.kl_anchor_weight * anchor
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        return {"jsd": float(jsd.detach()), "anchor_kl": float(anchor.detach()), "loss": float(loss.detach()),
                "tokens": p12.token_budget_report([{"prompt_ids": [1, 2], "response_ids": [3]}] * 3)}

    def unchanged_kld(self):
        with self.torch.no_grad():
            current = self.features @ self.a.T @ self.b.T
            return float(chunked_loss(self.head, current, self.torch.zeros_like(current), forward_kl, grad=False))


def run_training(engine, directory, protocol, train, replay, checks, steps):
    """Checkpoint true optimizer updates, then compare an uninterrupted 30 with 20+10."""
    torch = engine.torch
    directory.mkdir(parents=True, exist_ok=True)
    identity = directory / "protocol.json"
    if identity.is_file() and common.read_json(identity) != protocol:
        raise ValueError(f"checkpoint protocol mismatch in {directory}")
    common.save_json(identity, protocol)

    def path(name):
        return directory / f"{name}.pt"

    def save(name, curve):
        with common.atomic_file(path(name)) as stream:
            torch.save({"step": len(curve), "curve": curve, "weights": {
                key: value.detach() for key, value in engine.params.items()},
                "optimizer": engine.optimizer.state_dict(), "scheduler": engine.scheduler.state_dict()}, stream)

    def load(name):
        snapshot = torch.load(path(name), map_location="cpu", weights_only=False)
        if snapshot["step"] != len(snapshot["curve"]) or snapshot["weights"].keys() != engine.params.keys():
            raise ValueError("invalid training checkpoint")
        return snapshot

    def restore(name):
        snapshot = load(name)
        engine.new_optimizer()
        with torch.no_grad():
            for key, parameter in engine.params.items():
                parameter.copy_(snapshot["weights"][key])
        engine.optimizer.load_state_dict(snapshot["optimizer"])
        engine.scheduler.load_state_dict(snapshot["scheduler"])
        return snapshot["curve"]

    def advance(name, start, end, *, smoke, midpoint=False):
        curve = restore(name if path(name).is_file() else start)
        if len(curve) > end:
            raise ValueError("checkpoint is ahead of the requested training phase")
        for step in range(len(curve), end):
            curve.append(engine.advance(step, train, replay, checks, smoke=smoke))
            if midpoint and step + 1 == reference.SMOKE_MIDPOINT:
                save("midpoint", curve)
            if (step + 1) % 5 == 0 or step + 1 == end:
                save(name, curve)
        return curve

    if not path("initial").is_file():
        engine.new_optimizer()
        save("initial", [])
    advance("continuous", "initial", reference.SMOKE_END, smoke=True, midpoint=True)
    if load("midpoint")["step"] != reference.SMOKE_MIDPOINT:
        raise RuntimeError("incorrect 20-step checkpoint")
    advance("resumed", "midpoint", reference.SMOKE_END, smoke=True)
    signatures = {name: reference.state_signature(load(name)) for name in ("continuous", "resumed")}
    parity = resume_parity(load("continuous"), load("resumed"), cuda=bool(torch.cuda.is_available()))
    print(f"20/10 parity: exact_hash_match={parity['exact_hash_match']} "
          f"max_abs_diff={parity['max_abs_diff']:.3e} tensor={parity['max_abs_diff_tensor']}", flush=True)
    if not parity["passed"]:
        raise RuntimeError(f"20/10 resume parity failed: max_abs_diff={parity['max_abs_diff']:.3e} "
                           f"tensor={parity['max_abs_diff_tensor']}")
    smoke = {**parity, "passed": True, "checkpoint_steps": reference.SMOKE_MIDPOINT,
             "resumed_steps": reference.SMOKE_END - reference.SMOKE_MIDPOINT,
             "final_step": reference.SMOKE_END, "signature": signatures["resumed"]}
    curve = advance("main", "initial", steps, smoke=False)
    return smoke, curve


def select_eval_backend(args):
    if args.dry_run or args.eval_backend == "pytorch":
        return "pytorch"
    if args.eval_backend == "vllm":
        return "vllm"
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] >= 10:
        return "pytorch"
    return "vllm" if importlib.util.find_spec("vllm") else "pytorch"


class VLLMEvaluator:
    def __init__(self, args, adapter):
        import inspect

        from transformers import GenerationConfig
        from vllm import LLM, EngineArgs, SamplingParams
        from vllm.lora.request import LoRARequest

        options = dict(model=MODEL, revision=REVISION, tokenizer_revision=REVISION, dtype="bfloat16",
                       max_model_len=max(3072, max(args.max_new_tokens, args.guard_max_new_tokens) + 1024),
                       max_num_seqs=16, gpu_memory_utilization=.90, enable_lora=True,
                       max_loras=2, max_lora_rank=p12.UNIFORM_RANK)
        if ("limit_mm_per_prompt" in inspect.signature(EngineArgs).parameters
                or "limit_mm_per_prompt" in inspect.signature(LLM).parameters):
            options["limit_mm_per_prompt"] = {"image": 0}
        self.llm = LLM(**options)
        self.tokenizer = self.llm.get_tokenizer()
        self.sampling = SamplingParams
        self.request = LoRARequest(STACK, 1, str(adapter))
        eos = GenerationConfig.from_pretrained(MODEL, revision=REVISION).eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)

    def prompt(self, text):
        return chat_prompt(self.tokenizer, text)

    def generate(self, arm, prompts, draws, seed, max_new):
        inputs = [{"prompt_token_ids": prompt} for prompt in prompts]
        params = [self.sampling(n=draws, temperature=.7, top_p=.95, top_k=-1, max_tokens=max_new,
                                stop_token_ids=self.eos, seed=seed + i, detokenize=False)
                  for i in range(len(prompts))]
        outputs = self.llm.generate(inputs, params, lora_request=self.request if arm == STACK else None,
                                    use_tqdm=False)
        result = []
        for prompt, output in zip(prompts, outputs, strict=True):
            completions = sorted(output.outputs, key=lambda completion: completion.index)
            if [value.index for value in completions] != list(range(draws)):
                raise RuntimeError(f"incomplete vLLM draws for {arm}")
            draws_for_prompt = []
            for value in completions:
                tokens = list(value.token_ids)
                if value.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"unexpected vLLM completion status: {value.finish_reason}")
                ended = value.finish_reason == "stop"
                draws_for_prompt.append({"tokens": tokens, "truncated": not ended,
                                         "text": decode_completion(self.tokenizer, prompt, tokens, ended, self.eos)})
            result.append(draws_for_prompt)
        return result


def score_bugfixes(items, batches):
    per_item = {}
    for bug, draws in zip(items, batches, strict=True):
        if len(draws) != EVAL_DRAWS:
            raise ValueError("each held-out bug requires four draws")
        per_item[bug.name] = [verify_answer(bug, draw["text"], draw["truncated"]) for draw in draws]
    hits = [sum(row["passed"] for row in draws) for draws in per_item.values()]
    return {"pass_at_1": statistics.fmean(n / EVAL_DRAWS for n in hits),
            "pass_at_4": statistics.fmean(n > 0 for n in hits), "per_item": per_item}


def score_guards(items, outputs):
    verdicts, counts = {}, {suite: {"pass": 0, "total": 0} for suite in p12.GUARD_SUITES}
    for item, draws in zip(items, outputs, strict=True):
        record, = draws
        verdict = reference.guard_pass(item, record["text"], record["truncated"])
        counts[item["suite"]]["pass"] += int(verdict)
        counts[item["suite"]]["total"] += 1
        verdicts[item["id"]] = {"passed": verdict, "truncated": record["truncated"]}
    return counts, verdicts


def evaluate(engine, args, heldout, guards):
    bug_prompts = [engine.prompt(bug.prompt) for bug in heldout]
    guard_prompts = [engine.prompt(guard["text"]) for guard in guards]
    scores, frozen = {arm: {} for arm in ARMS}, {}
    for arm in ARMS:
        for seed in p12.FIXED_SEEDS:
            bug_draws = engine.generate(arm, bug_prompts, EVAL_DRAWS, seed, args.max_new_tokens)
            guard_draws = engine.generate(arm, guard_prompts, 1, seed, args.guard_max_new_tokens)
            scores[arm][seed] = score_bugfixes(heldout, bug_draws)
            counts, cases = score_guards(guards, guard_draws)
            scores[arm][seed].update(guards=counts, guard_cases=cases)
            if arm == BASE:
                frozen[seed] = [draws[0]["tokens"] for draws in guard_draws]
    return scores, frozen


def vllm_worker(args, adapter, guards, output):
    # A separate process releases vLLM executors, CUDA graphs and KV allocations before PyTorch reload.
    scores, frozen = evaluate(VLLMEvaluator(args, adapter), args, HELDOUT, guards)
    common.save_json(output, {"scores": scores, "frozen": frozen})


def run_vllm(args, adapter, guards):
    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / "evaluation.json"
        worker = multiprocessing.get_context("spawn").Process(target=vllm_worker,
                                                               args=(args, adapter, guards, output))
        worker.start()
        try:
            worker.join()
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        if worker.exitcode != 0 or not output.is_file():
            raise RuntimeError(f"vLLM evaluation worker exited with status {worker.exitcode}")
        payload = common.read_json(output)
    scores = {arm: {int(seed): row for seed, row in rows.items()} for arm, rows in payload["scores"].items()}
    frozen = {int(seed): tokens for seed, tokens in payload["frozen"].items()}
    return scores, frozen


def measure_unchanged_kld(engine, guards, frozen):
    values = {}
    for seed, continuations in frozen.items():
        rows = {}
        for guard, tokens in zip(guards, continuations, strict=True):
            if not tokens:
                raise RuntimeError("missing frozen-base continuation for the KL gate")
            prompt = engine.prompt(guard["text"])
            loss = float(engine.sequence_loss(prompt, prompt, tokens, forward_kl, grad=False))
            if not math.isfinite(loss):
                raise ValueError("nonfinite prior-role KLD")
            rows[guard["id"]] = max(0., loss)
        values[seed] = rows
    return statistics.fmean(value for rows in values.values() for value in rows.values()), values


def retention_and_verdict(scores, kld, smoke):
    target = {}
    for arm in ARMS:
        target[arm] = {seed: {**scores[arm][seed], "target": scores[arm][seed]["pass_at_1"]}
                       for seed in p12.FIXED_SEEDS}
    retention = p12.evaluate_stage_retention(
        target[BASE], target[STACK], guard_floor=GUARD_FLOOR, tolerance=0.)
    aggregate = {arm: {key: statistics.fmean(scores[arm][seed][key] for seed in p12.FIXED_SEEDS)
                       for key in ("pass_at_1", "pass_at_4")} for arm in ARMS}
    deltas = [aggregate[STACK][key] - aggregate[BASE][key] for key in aggregate[BASE]]
    if not smoke["passed"] or retention["stacked_decision"] != "PROMOTE_STACK" or not 0 <= kld <= KLD_LIMIT:
        verdict = "HOLD_KEEP_BASE"
    elif min(deltas) < 0 or max(deltas) <= 0:
        verdict = "DROP"
    else:
        verdict = "GO"
    return aggregate, retention, verdict


def dry_evaluation(guards):
    scores = {arm: {} for arm in ARMS}
    items = HELDOUT[:2]
    selected = [next(row for row in guards if row["suite"] == suite) for suite in p12.GUARD_SUITES]
    guard_draws = [[{"text": item["gold"] if item["suite"] == "instruction" else
                     f"<tool_call>{json.dumps(item['gold'])}</tool_call>", "truncated": False}] for item in selected]
    for arm in ARMS:
        draws = [[{"text": fenced(bug.patch if arm == STACK else bug.source()), "truncated": False}]
                 * EVAL_DRAWS for bug in items]
        for seed in p12.FIXED_SEEDS:
            scores[arm][seed] = score_bugfixes(items, draws)
            counts, cases = score_guards(selected, guard_draws)
            scores[arm][seed].update(guards=counts, guard_cases=cases)
    return scores


def real_evaluation(args, engine, adapter, guards, backend):
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    fallback = None
    if backend == "vllm":
        try:
            scores, frozen = run_vllm(args, adapter, guards)
        except Exception as error:
            if args.eval_backend != "auto":
                raise
            backend = "pytorch"
            fallback = f"{type(error).__name__}: {error}"
        engine = TorchPilot(args)
        result = set_peft_model_state_dict(engine.model, load_peft_weights(str(adapter), device="cpu"))
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise RuntimeError("could not restore the adapter for PyTorch evaluation")
    if backend == "pytorch":
        scores, frozen = evaluate(engine, args, HELDOUT, guards)
    kld, per_guard = measure_unchanged_kld(engine, guards, frozen)
    return scores, kld, per_guard, backend, fallback


def package(out, archive, receipt):
    adapter = out / GGUF_NAME
    if common.sha256_file(adapter) != receipt["adapter"]["sha256"]:
        raise ValueError("adapter checksum changed before packaging")
    manifest = out / "receipt.json"
    common.save_json(manifest, receipt)
    checksums = out / "SHA256SUMS"
    files = (adapter, manifest)
    with common.atomic_file(checksums) as stream:
        for path in files:
            stream.write(f"{common.sha256_file(path)}  {path.name}\n".encode())
    if archive:
        with common.atomic_file(archive) as stream, tarfile.open(fileobj=stream, mode="w:gz") as tar:
            for path in (*files, checksums):
                tar.add(path, arcname=path.name, recursive=False)


def run(args):
    if not args.dry_run:
        torch = configure_torch(args.seed)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("real mode requires a BF16-capable CUDA GPU")
    backend = select_eval_backend(args)
    train, replay, guards, decontam, checks = prepare_data(args.extra_heldout_jsonl, dry=args.dry_run)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    spec = p12.build_lora_spec(len(LAYER_TYPES))
    protocol = {"task": TASK, "model": MODEL, "revision": REVISION, "architecture": ARCHITECTURE,
                "mode": "dry" if args.dry_run else "real", "lambda": 1.,
                "kl_anchor_weight": args.kl_anchor_weight, "seed": args.seed, "steps": args.steps,
                "learning_rate": args.learning_rate, "train_max_new_tokens": args.train_max_new_tokens,
                "skip_vision": args.skip_vision, "lora": spec,
                "data_sha256": common.digest([[vars(bug) for bug in train], replay, checks]),
                "evaluation_sha256": common.digest([[vars(bug) for bug in HELDOUT], guards])}
    # Keep JSON key types identical on a later Drive mount.
    protocol = json.loads(json.dumps(protocol))
    engine = DryPilot(args) if args.dry_run else TorchPilot(args)
    smoke, curve = run_training(engine, args.checkpoint_dir, protocol, train, replay, checks, args.steps)
    adapter = write_gguf(args.out_dir / GGUF_NAME, engine.params,
                         engine.shapes if args.dry_run else projection_shapes())
    del engine.optimizer, engine.scheduler
    per_guard, fallback = None, None
    if args.dry_run:
        scores, kld = dry_evaluation(guards), max(0., engine.unchanged_kld())
    else:
        peft_path = args.checkpoint_dir / "peft"
        if backend == "vllm":
            engine.model.save_pretrained(peft_path)
            del engine
            gc.collect()
            torch.cuda.empty_cache()
            engine = None
        scores, kld, per_guard, backend, fallback = real_evaluation(args, engine, peft_path, guards, backend)
    aggregate, retention, verdict = retention_and_verdict(scores, kld, smoke)
    receipt = {"protocol": protocol, "adapter": adapter, "decontamination": decontam,
               "fixtures_verified": len(checks), "train_items": len(train), "heldout_items": len(HELDOUT),
               "evaluated_items": len(HELDOUT[:2] if args.dry_run else HELDOUT),
               "replay_sizes": {suite: len(rows) for suite, rows in replay.items()},
               "examples_per_step": {"bugfix": 1, **dict.fromkeys(p12.GUARD_SUITES, 1)},
               "training_curve": curve, "resume_smoke": smoke, "scores": aggregate, "by_seed": scores,
               "retention": retention, "unchanged_output_kld": kld, "kld_by_guard": per_guard,
               "eval_backend": "fixture" if args.dry_run else backend, "eval_backend_fallback": fallback,
               "eval_draws": EVAL_DRAWS, "max_new_tokens": args.max_new_tokens,
               "guard_max_new_tokens": args.guard_max_new_tokens,
               "verdict": "DRY_RUN" if args.dry_run else verdict}
    if args.dry_run:
        receipt["fixture_verdict"] = verdict
    package(args.out_dir, args.out_tar, receipt)
    return receipt


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mode", choices=("dry", "real"), default="dry")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-vision", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep any loaded vision tower on CPU")
    parser.add_argument("--resume-smoke", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-backend", choices=("auto", "vllm", "pytorch"), default="auto")
    parser.add_argument("--extra-heldout-jsonl", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, help="Persistent checkpoint directory, e.g. on Drive")
    parser.add_argument("--out-dir", type=Path, default=Path("sdpo_stack_27b_out"))
    parser.add_argument("--out-tar", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--kl-anchor-weight", type=float, default=.25)
    parser.add_argument("--train-max-new-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--guard-max-new-tokens", type=int, default=1024)
    args = parser.parse_args(argv)
    args.dry_run = args.dry_run or args.mode == "dry"
    if args.steps is None:
        args.steps = 2 if args.dry_run else 96
    if not args.resume_smoke:
        parser.error("the 20/10 resume smoke is mandatory")
    if min(args.steps, args.train_max_new_tokens, args.max_new_tokens, args.guard_max_new_tokens) < 1:
        parser.error("steps and token caps must be positive")
    if not (math.isfinite(args.learning_rate) and args.learning_rate > 0
            and math.isfinite(args.kl_anchor_weight) and args.kl_anchor_weight > 0):
        parser.error("learning rate and KL anchor weight must be finite and positive")
    if args.checkpoint_dir is None:
        if not args.dry_run:
            parser.error("--mode real requires --checkpoint-dir on persistent storage")
        args.checkpoint_dir = args.out_dir / "checkpoints"
    if args.out_tar and args.out_tar.resolve() in {
        (args.out_dir / name).resolve() for name in (GGUF_NAME, "receipt.json", "SHA256SUMS")
    }:
        parser.error("--out-tar must be separate from bundle members")
    return args


def main(argv=None):
    receipt = run(parse_args(argv))
    print(json.dumps({"task": TASK, "verdict": receipt["verdict"], "scores": receipt["scores"],
                      "unchanged_output_kld": receipt["unchanged_output_kld"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
