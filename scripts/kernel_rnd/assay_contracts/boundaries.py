"""Deterministic CPU boundary cases for assessment scorers."""

from dataclasses import asdict, dataclass
from math import cos, isclose, sin

from .assessment import canonical_digest


@dataclass(frozen=True)
class BoundaryCase:
    name: str
    family: str
    shape: tuple[int, ...]
    absolute_tolerance: float
    relative_tolerance: float
    inputs: tuple[float, ...]
    expected: tuple[float, ...]

    def matches(self, values: tuple[float, ...]) -> bool:
        return len(values) == len(self.expected) and all(
            isclose(value, expected, abs_tol=self.absolute_tolerance,
                    rel_tol=self.relative_tolerance)
            for value, expected in zip(values, self.expected, strict=True)
        )


def _row_sum(rows: int, columns: int) -> BoundaryCase:
    # Each row has distinct sentinels in the final two columns.
    return BoundaryCase(
        f"row-sum-{rows}x{columns}", "reduction", (rows, columns), 1e-6, 1e-7,
        tuple(
            float(row + 1) if column == columns - 2 else
            float(2 * row + 3) if column == columns - 1 else 0.0
            for row in range(rows) for column in range(columns)
        ),
        tuple(float(3 * row + 4) for row in range(rows)),
    )


def boundary_table() -> tuple[BoundaryCase, ...]:
    # Rectangular, right-aligned causal visibility with two cached tokens.
    queries, keys = 3, 5
    positions = (0, 1, 2047, 2048, 2050)
    return (
        _row_sum(5, 2050),
        _row_sum(7, 103),
        BoundaryCase(
            "causal-cached-prefix", "causal-mask", (queries, keys), 0.0, 0.0,
            (float(keys - queries),),
            tuple(float(key <= query + keys - queries)
                  for query in range(queries) for key in range(keys)),
        ),
        BoundaryCase(
            "rotary-position-boundary", "rotary-index", (len(positions), 2), 1e-6, 1e-6,
            tuple(map(float, positions)),
            tuple(component for position in positions
                  for component in (cos(position), sin(position))),
        ),
    )


def boundary_table_digest(table: tuple[BoundaryCase, ...]) -> str:
    names = {case.name for case in table}
    if len(names) != len(table):
        raise ValueError("boundary case names must be unique")
    return canonical_digest({
        "schema": "akx.boundary-table.v1",
        "cases": [asdict(case) for case in sorted(table, key=lambda case: case.name)],
    })
