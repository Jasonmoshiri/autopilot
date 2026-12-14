"""Load past cases: what the AI said, what a person decided, and how sure the AI was."""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path


class DataError(ValueError):
    """The case file can't be used as given. The message says which row and why."""


@dataclass(frozen=True)
class Case:
    id: str
    confidence: float | None
    correct: bool
    segment: str | None = None
    cost: float = 1.0
    ai: str | None = None
    human: str | None = None


@dataclass
class Dataset:
    cases: list[Case]
    source: str
    columns: dict[str, str]
    notes: list[str] = field(default_factory=list)

    @property
    def segments(self) -> list[str]:
        return sorted({c.segment for c in self.cases if c.segment is not None})


ALIASES: dict[str, tuple[str, ...]] = {
    "id": ("id", "case_id", "ticket_id", "uid", "key"),
    "confidence": ("confidence", "conf", "score", "probability", "prob", "ai_confidence"),
    "correct": ("correct", "is_correct", "ai_correct", "agree", "agreed", "match"),
    "ai": ("ai", "ai_answer", "ai_decision", "prediction", "predicted", "pred", "model"),
    "human": ("human", "human_decision", "reviewer", "label", "gold", "truth", "actual", "expected"),
}

_TRUE = {"1", "true", "t", "yes", "y", "correct", "right", "ok"}
_FALSE = {"0", "false", "f", "no", "n", "wrong", "incorrect"}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def read_rows(path: str | Path) -> list[dict[str, object]]:
    """Rows from CSV, TSV, JSON Lines or a JSON array of objects."""
    p = Path(path)
    if not p.is_file():
        raise DataError(f"{p}: no such file")
    text = p.read_text(encoding="utf-8-sig")
    suffix = p.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise DataError(f"{p.name} line {n}: not valid JSON ({e.msg})") from None
        return _objects(rows, p)
    if suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise DataError(f"{p.name}: not valid JSON ({e.msg}, line {e.lineno})") from None
        if isinstance(data, dict):
            data = data.get("cases", data.get("rows"))
        if not isinstance(data, list):
            raise DataError(f"{p.name}: expected a list of cases")
        return _objects(data, p)
    dialect = csv.excel_tab if suffix == ".tsv" else csv.excel
    return list(csv.DictReader(text.splitlines(), dialect=dialect))


def _objects(rows: list, p: Path) -> list[dict[str, object]]:
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise DataError(f"{p.name} case {n}: expected an object with named fields")
    return rows


def pick_columns(header: list[str], given: dict[str, str | None]) -> dict[str, str]:
    """Match the roles we need to the file's columns, by name given or by common name."""
    lookup = {_norm(h): h for h in header}
    chosen: dict[str, str] = {}
    for role, name in given.items():
        if name:
            if _norm(name) not in lookup:
                raise DataError(f"no column named {name!r}; the file has: {', '.join(header)}")
            chosen[role] = lookup[_norm(name)]
    for role, names in ALIASES.items():
        if role in chosen or given.get(role):
            continue
        for name in names:
            if name in lookup and lookup[name] not in chosen.values():
                chosen[role] = lookup[name]
                break
    return chosen


def _truth(value: object, where: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = _norm(str(value))
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise DataError(f"{where}: can't read {value!r} as right or wrong (use 1/0, true/false or yes/no)")


def _number(value: object, where: str, what: str) -> float:
    if isinstance(value, bool):
        raise DataError(f"{where}: {what} is {value!r}, not a number")
    try:
        x = float(str(value).strip().rstrip("%")) if not isinstance(value, (int, float)) else float(value)
    except ValueError:
        raise DataError(f"{where}: {what} is {value!r}, not a number") from None
    if not math.isfinite(x):
        raise DataError(f"{where}: {what} is {value!r}")
    return x


def load(
    path: str | Path,
    *,
    confidence: str | None = None,
    correct: str | None = None,
    ai: str | None = None,
    human: str | None = None,
    segment: str | None = None,
    cost: str | None = None,
    id: str | None = None,
    need_confidence: bool = True,
) -> Dataset:
    rows = read_rows(path)
    name = Path(path).name
    if not rows:
        raise DataError(f"{name}: no cases")
    header = list(dict.fromkeys(k for row in rows for k in row))
    given = {"confidence": confidence, "correct": correct, "ai": ai, "human": human,
             "segment": segment, "cost": cost, "id": id}
    cols = pick_columns(header, given)
    notes: list[str] = []

    if need_confidence and "confidence" not in cols:
        raise DataError(f"{name}: no confidence column; name it with --confidence (the file has: {', '.join(header)})")
    if "correct" not in cols and not ("ai" in cols and "human" in cols):
        raise DataError(
            f"{name}: can't tell which cases the AI got right. Give a column of 1/0 with --correct, "
            f"or the AI's answer and the person's decision with --ai and --human (the file has: {', '.join(header)})"
        )
    if "correct" not in cols:
        notes.append(f"right or wrong comes from comparing {cols['ai']!r} with {cols['human']!r}, ignoring case and spacing")

    plain: list[float] = []  # confidences written without a % sign
    marked: list[bool] = []
    cases: list[Case] = []
    for n, row in enumerate(rows, 1):
        where = f"{name} case {n}"
        conf_value = row.get(cols["confidence"]) if "confidence" in cols else None
        if conf_value in (None, ""):
            if need_confidence:
                raise DataError(f"{where}: no confidence")
            conf = None
        else:
            conf = _number(conf_value, where, "confidence")
            if str(conf_value).strip().endswith("%"):
                conf /= 100
            else:
                plain.append(conf)
        marked.append(conf is not None and str(conf_value).strip().endswith("%"))

        ai_value = row.get(cols["ai"]) if "ai" in cols else None
        human_value = row.get(cols["human"]) if "human" in cols else None
        if "correct" in cols:
            value = row.get(cols["correct"])
            if value in (None, ""):
                raise DataError(f"{where}: no right-or-wrong value")
            ok = _truth(value, where)
        else:
            if ai_value in (None, "") or human_value in (None, ""):
                raise DataError(f"{where}: needs both the AI's answer and the person's decision")
            ok = _norm(str(ai_value)) == _norm(str(human_value))

        seg = None
        if "segment" in cols:
            v = row.get(cols["segment"])
            seg = None if v in (None, "") else str(v)
        weight = 1.0
        if "cost" in cols:
            v = row.get(cols["cost"])
            weight = 1.0 if v in (None, "") else _number(v, where, "cost")
            if weight < 0:
                raise DataError(f"{where}: cost can't be negative")
        case_id = str(row.get(cols["id"])) if "id" in cols and row.get(cols["id"]) not in (None, "") else str(n)
        cases.append(Case(case_id, conf, ok, seg,
                          weight, None if ai_value is None else str(ai_value),
                          None if human_value is None else str(human_value)))

    known = [c.confidence for c in cases if c.confidence is not None]
    if known and min(known) < 0:
        raise DataError(f"{name}: confidences must not be negative (lowest is {min(known)})")
    if plain and max(plain) > 1:
        if max(plain) > 100:
            raise DataError(f"{name}: confidences must be between 0 and 1, or 0 and 100 (highest is {max(plain)})")
        notes.append("confidences above 1 were read as percentages")
        cases = [c if c.confidence is None or pct else
                 Case(c.id, c.confidence / 100, c.correct, c.segment, c.cost, c.ai, c.human)
                 for c, pct in zip(cases, marked)]
    if any(c.confidence is not None and c.confidence > 1 for c in cases):
        raise DataError(f"{name}: a confidence is above 100%")
    return Dataset(cases, name, cols, notes)
