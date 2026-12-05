"""Minimal in-memory connection emulating the psycopg dict-row surface.

Only the SQL shapes issued by ``domain.shift_verification`` (and the shared
``domain.rubbings.rubbing`` lookup) are supported, so the whole three-seat
state machine runs without a PostgreSQL server.
"""
import re
from contextlib import contextmanager

from psycopg.types.json import Jsonb


def unwrap(value):
    if isinstance(value, Jsonb):
        return value.obj
    return value


class FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class FakeConn:
    def __init__(self):
        self.tables = {
            "verification_shifts": [],
            "paper_issues": [],
            "shift_verifications": [],
            "shift_plans": [],
            "edge_rubbings": [],
            "reading_exemplars": [],
        }

    def execute(self, sql, params=None):
        params = tuple(unwrap(p) for p in (params or ()))
        key = " ".join(sql.split()).replace(" FOR UPDATE", "")
        t = self.tables

        # ---- reads -------------------------------------------------------
        if key.startswith("SELECT code FROM verification_shifts WHERE code="):
            return FakeResult([r for r in t["verification_shifts"] if r["code"] == params[0]])
        if key.startswith("SELECT * FROM verification_shifts WHERE code="):
            return FakeResult([r for r in t["verification_shifts"] if r["code"] == params[0]])
        if key.startswith("SELECT * FROM verification_shifts ORDER BY"):
            return FakeResult(sorted(t["verification_shifts"], key=lambda r: r["code"], reverse=True))
        if key.startswith("SELECT * FROM paper_issues WHERE shift_code="):
            rows = [r for r in t["paper_issues"] if r["shift_code"] == params[0]]
            return FakeResult(sorted(rows, key=lambda r: r["seat_no"]))
        if key.startswith("SELECT * FROM paper_issues WHERE issue_ref="):
            return FakeResult([r for r in t["paper_issues"] if r["issue_ref"] == params[0]])
        if key.startswith("SELECT 1 FROM paper_issues WHERE rubbing_code="):
            found = [r for r in t["paper_issues"] if r["rubbing_code"] == params[0]]
            return FakeResult([{"?column?": 1}] if found else [])
        if key.startswith("SELECT * FROM edge_rubbings WHERE code="):
            return FakeResult([r for r in t["edge_rubbings"] if r["code"] == params[0]])
        if key.startswith("SELECT r.* FROM edge_rubbings r WHERE NOT EXISTS"):
            issued = {r["rubbing_code"] for r in t["paper_issues"]}
            verified = {r["rubbing_code"] for r in t["shift_verifications"]}
            rows = [r for r in t["edge_rubbings"]
                    if r["code"] not in issued and r["code"] not in verified]
            return FakeResult(sorted(rows, key=lambda r: r["code"]))
        if key.startswith("SELECT code, glyph_trace, ink_balance, orientation FROM reading_exemplars"):
            return FakeResult(list(t["reading_exemplars"]))
        if key.startswith("SELECT * FROM shift_plans WHERE shift_code="):
            return FakeResult([r for r in t["shift_plans"] if r["shift_code"] == params[0]])
        if key.startswith("SELECT * FROM shift_verifications WHERE verification_ref="):
            return FakeResult([r for r in t["shift_verifications"]
                               if r["verification_ref"] == params[0]])
        if key.startswith("SELECT * FROM shift_verifications WHERE shift_code="):
            rows = [r for r in t["shift_verifications"] if r["shift_code"] == params[0]]
            return FakeResult(sorted(rows, key=lambda r: r["recorded_at"]))
        if key.startswith("SELECT 1 FROM shift_verifications WHERE rubbing_code="):
            found = [r for r in t["shift_verifications"] if r["rubbing_code"] == params[0]]
            return FakeResult([{"?column?": 1}] if found else [])

        # ---- writes ------------------------------------------------------
        if key.startswith("INSERT INTO verification_shifts"):
            row = dict(zip(("code", "seat_capacity", "created_by"), params))
            row.update(status="open", created_at="NOW", closed_at=None)
            t["verification_shifts"].append(row)
            return FakeResult([row] if "RETURNING" in key else [])
        if key.startswith("INSERT INTO paper_issues"):
            row = dict(zip(("issue_ref", "shift_code", "seat_no", "rubbing_code",
                            "frame_code", "plate_marker", "issued_by"), params))
            row.update(status="issued", issued_at="NOW")
            t["paper_issues"].append(row)
            return FakeResult([row] if "RETURNING" in key else [])
        if key.startswith("INSERT INTO reading_exemplars"):
            row = dict(zip(("code", "glyph_trace", "ink_balance", "orientation"), params))
            if not any(r["code"] == row["code"] for r in t["reading_exemplars"]):
                t["reading_exemplars"].append(row)
            return FakeResult([])
        if key.startswith("INSERT INTO shift_verifications"):
            row = dict(zip(("verification_ref", "issue_ref", "shift_code", "rubbing_code",
                            "orientation", "example_code", "recorded_by"), params))
            row.update(recorded_at="NOW")
            t["shift_verifications"].append(row)
            return FakeResult([row] if "RETURNING" in key else [])
        if key.startswith("INSERT INTO shift_plans"):
            code, digest, orders, chosen, completion = params
            row = {"shift_code": code, "training_digest": digest, "orders": orders,
                   "chosen_order": chosen, "completion": completion, "updated_at": "NOW"}
            t["shift_plans"] = [r for r in t["shift_plans"] if r["shift_code"] != code]
            t["shift_plans"].append(row)
            return FakeResult([row] if "RETURNING" in key else [])
        if key.startswith("UPDATE paper_issues SET status="):
            literal = re.search(r"status='(\w+)'", key)
            if literal:
                status, issue_ref = literal.group(1), params[0]
            else:
                status, issue_ref = params
            for row in t["paper_issues"]:
                if row["issue_ref"] == issue_ref:
                    row["status"] = status
            return FakeResult([])

        raise AssertionError(f"unhandled SQL: {key}")

    @contextmanager
    def transaction(self):
        yield self
