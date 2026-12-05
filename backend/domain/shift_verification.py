"""Three-seat shift allocation: issue one sheet per call and re-pick seats.

Rules implemented here (see ``domain.shift_selection`` for the policy):

* A shift always has three seats; every paper-issue call creates exactly one
  ``paper_issues`` row and occupies the next free seat. Already-issued sheets
  count toward the three.
* New sheets come from rubbings never issued (``paper_issues``) and never
  physically verified (``shift_verifications``); at most one sheet per plate
  inside a shift, enforced both in the enumerator and by database unique
  constraints.
* Concurrent submissions share the same three seats: the shift row is taken
  ``FOR UPDATE`` and seat/plate/sheet uniqueness is backed by constraints.
* A late verification record is appended to the teaching samples under the
  physical orientation it reports; the issued sheet stays verified, and the
  plan for the still-empty seats is recomputed against the new 教样.
"""
from typing import Any

from pydantic import BaseModel

from core.errors import DomainError
from domain.rubbings import rubbing
from domain.shift_selection import SEAT_COUNT, build_selection
from domain.trace_samples import Direction
from domain.stock import Ref
from domain.ngram_model import teaching_digest
from psycopg.types.json import Jsonb


class ShiftInput(BaseModel):
    code: Ref


class PaperIssueInput(BaseModel):
    issue_ref: Ref
    # When omitted the interface dispenses the next sheet of the current
    # policy-chosen order (one sheet per call).
    rubbing_code: Ref | None = None


class VerificationInput(BaseModel):
    verification_ref: Ref
    issue_ref: Ref
    orientation: Direction
    example_code: Ref | None = None


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------

def shift_row(conn, code: str, *, lock: bool = False) -> dict[str, Any]:
    sql = "SELECT * FROM verification_shifts WHERE code=%s"
    if lock:
        sql += " FOR UPDATE"
    row = conn.execute(sql, (code,)).fetchone()
    if not row:
        raise DomainError(404, "Verification shift not found")
    return row


def issues_for(conn, shift_code: str, *, lock: bool = False) -> list[dict[str, Any]]:
    sql = "SELECT * FROM paper_issues WHERE shift_code=%s ORDER BY seat_no"
    if lock:
        sql += " FOR UPDATE"
    return conn.execute(sql, (shift_code,)).fetchall()


def verification_row(conn, verification_ref: str):
    return conn.execute(
        "SELECT * FROM shift_verifications WHERE verification_ref=%s",
        (verification_ref,),
    ).fetchone()


def plan_row(conn, shift_code: str):
    return conn.execute(
        "SELECT * FROM shift_plans WHERE shift_code=%s", (shift_code,)
    ).fetchone()


def detail(conn, code: str) -> dict[str, Any]:
    current = shift_row(conn, code)
    return {
        **current,
        "issues": issues_for(conn, code),
        "verifications": conn.execute(
            "SELECT * FROM shift_verifications WHERE shift_code=%s ORDER BY recorded_at",
            (code,),
        ).fetchall(),
        "plan": plan_row(conn, code),
    }


def list_shifts(conn) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT * FROM verification_shifts ORDER BY created_at DESC, code"
    ).fetchall()


def get_issue(conn, issue_ref: str) -> dict[str, Any]:
    row = conn.execute(
        "SELECT * FROM paper_issues WHERE issue_ref=%s", (issue_ref,)
    ).fetchone()
    if not row:
        raise DomainError(404, "Paper issue not found")
    return row


def _rubbing_used(conn, rubbing_code: str) -> bool:
    if conn.execute(
        "SELECT 1 FROM paper_issues WHERE rubbing_code=%s LIMIT 1", (rubbing_code,)
    ).fetchone():
        return True
    if conn.execute(
        "SELECT 1 FROM shift_verifications WHERE rubbing_code=%s LIMIT 1",
        (rubbing_code,),
    ).fetchone():
        return True
    return False


def candidate_sheets(conn) -> list[dict[str, Any]]:
    """Never-issued, never-verified rubbings available to fill empty seats."""
    return conn.execute(
        "SELECT r.* FROM edge_rubbings r "
        "WHERE NOT EXISTS (SELECT 1 FROM paper_issues p WHERE p.rubbing_code = r.code) "
        "AND NOT EXISTS (SELECT 1 FROM shift_verifications v WHERE v.rubbing_code = r.code) "
        "ORDER BY r.code"
    ).fetchall()


def _exemplars(conn) -> list[dict[str, Any]]:
    return conn.execute(
        "SELECT code, glyph_trace, ink_balance, orientation "
        "FROM reading_exemplars ORDER BY code"
    ).fetchall()


# ---------------------------------------------------------------------------
# Plan evaluation / persistence
# ---------------------------------------------------------------------------

def evaluate(conn, code: str) -> dict[str, Any]:
    """Live evaluation of every feasible order under the current 教样."""
    shift = shift_row(conn, code)
    issues = issues_for(conn, code)
    fixed = [rubbing(conn, item["rubbing_code"]) for item in issues]
    selection = build_selection(fixed, candidate_sheets(conn), _exemplars(conn),
                               seat_count=shift["seat_capacity"])
    selection["shift_code"] = code
    return selection


def _persist_plan(conn, code: str, selection: dict[str, Any], digest: str) -> dict[str, Any]:
    chosen = selection["chosen_order"]
    completion = selection["completion_codes"]
    return conn.execute(
        "INSERT INTO shift_plans(shift_code,training_digest,orders,chosen_order,completion) "
        "VALUES (%s,%s,%s,%s,%s) "
        "ON CONFLICT (shift_code) DO UPDATE SET training_digest=EXCLUDED.training_digest,"
        "orders=EXCLUDED.orders,chosen_order=EXCLUDED.chosen_order,"
        "completion=EXCLUDED.completion,updated_at=now() RETURNING *",
        (code, digest, Jsonb(selection["selection"]["orders"]),
         Jsonb(chosen), Jsonb(completion)),
    ).fetchone()


def recompute_plan(conn, code: str) -> dict[str, Any]:
    selection = evaluate(conn, code)
    digest = teaching_digest(_exemplars(conn))
    _persist_plan(conn, code, selection, digest)
    return detail(conn, code)


# ---------------------------------------------------------------------------
# Shift lifecycle
# ---------------------------------------------------------------------------

def create_shift(conn, body: ShiftInput, actor: str) -> dict[str, Any]:
    found = conn.execute(
        "SELECT code FROM verification_shifts WHERE code=%s", (body.code,)
    ).fetchone()
    if found is not None:
        raise DomainError(409, "Verification shift already exists")
    conn.execute(
        "INSERT INTO verification_shifts(code,seat_capacity,status,created_by) "
        "VALUES (%s,%s,'open',%s) RETURNING *",
        (body.code, SEAT_COUNT, actor),
    )
    return detail(conn, body.code)


def _next_seat(issues: list[dict[str, Any]], capacity: int) -> int:
    occupied = {item["seat_no"] for item in issues}
    for seat in range(1, capacity + 1):
        if seat not in occupied:
            return seat
    raise DomainError(409, "All three verification seats are occupied")


def _auto_dispense_code(conn, shift: dict[str, Any], issues: list[dict[str, Any]]) -> str:
    """Pick the next sheet from the current chosen 单, recomputing when stale."""
    issued_codes = {item["rubbing_code"] for item in issues}
    digest = teaching_digest(_exemplars(conn))
    stored = plan_row(conn, shift["code"])

    if stored is not None and stored["training_digest"] == digest:
        for code in stored.get("completion") or []:
            if code in issued_codes or _rubbing_used(conn, code):
                continue
            return code

    # No usable plan: run the full policy against the current world and keep
    # the chosen completion as the order this shift executes sheet by sheet.
    selection = evaluate(conn, shift["code"])
    _persist_plan(conn, shift["code"], selection, digest)
    for code in selection["completion_codes"]:
        if code not in issued_codes and not _rubbing_used(conn, code):
            return code
    raise DomainError(409, "No eligible never-issued never-verified rubbing to fill a seat")


def issue_paper(conn, code: str, body: PaperIssueInput, actor: str) -> dict[str, Any]:
    # Serialize concurrent submissions on the same shift: the row lock makes
    # two simultaneous callers share (rather than duplicate) the three seats.
    shift = shift_row(conn, code, lock=True)
    if shift["status"] != "open":
        raise DomainError(409, "Verification shift is closed")

    replay = conn.execute(
        "SELECT * FROM paper_issues WHERE issue_ref=%s", (body.issue_ref,)
    ).fetchone()
    if replay is not None:
        if replay["shift_code"] != code:
            raise DomainError(409, "Issue reference belongs to another shift")
        return {**detail(conn, code), "last_issue": replay, "replayed": True}

    issues = issues_for(conn, code, lock=True)
    if len(issues) >= shift["seat_capacity"]:
        raise DomainError(409, "All three verification seats are occupied")
    seat_no = _next_seat(issues, shift["seat_capacity"])

    if body.rubbing_code is not None:
        sheet = rubbing(conn, body.rubbing_code)
        if _rubbing_used(conn, sheet["code"]):
            raise DomainError(409, "Rubbing has already been issued or verified")
        if any(item["plate_marker"] == sheet["plate_marker"] for item in issues):
            raise DomainError(409, "At most one sheet per plate in one shift")
        chosen_code = sheet["code"]
        explicit = True
    else:
        chosen_code = _auto_dispense_code(conn, shift, issues)
        sheet = rubbing(conn, chosen_code)
        if any(item["plate_marker"] == sheet["plate_marker"] for item in issues):
            raise DomainError(409, "At most one sheet per plate in one shift")
        explicit = False

    created = conn.execute(
        "INSERT INTO paper_issues(issue_ref,shift_code,seat_no,rubbing_code,"
        "frame_code,plate_marker,issued_by,status) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,'issued') RETURNING *",
        (body.issue_ref, code, seat_no, sheet["code"], sheet["frame_code"],
         sheet["plate_marker"], actor),
    ).fetchone()

    if explicit:
        # An out-of-plan sheet changes the execution set: re-evaluate the
        # remaining empty seats against the unchanged 教样.
        recompute_plan(conn, code)

    return {**detail(conn, code), "last_issue": created, "replayed": False,
            "dispensed": "requested" if explicit else "policy"}


def record_verification(conn, code: str, body: VerificationInput, actor: str) -> dict[str, Any]:
    """Add a late physical verification to 教样 and re-pick empty seats."""
    existing = verification_row(conn, body.verification_ref)
    if existing is not None:
        return detail(conn, code)

    issue = conn.execute(
        "SELECT * FROM paper_issues WHERE issue_ref=%s FOR UPDATE",
        (body.issue_ref,),
    ).fetchone()
    if issue is None:
        raise DomainError(404, "Paper issue not found")
    if issue["shift_code"] != code:
        raise DomainError(409, "Paper issue belongs to another shift")
    if issue["status"] == "verified":
        raise DomainError(409, "This issued sheet already has a verification record")

    example_code = body.example_code or f"LATE-{body.issue_ref}"
    sheet = rubbing(conn, issue["rubbing_code"])
    # The physical direction is authoritative: the late record joins 教样 in
    # the orientation the实物 actually has, even if the model read differed.
    conn.execute(
        "INSERT INTO reading_exemplars(code,glyph_trace,ink_balance,orientation) "
        "VALUES (%s,%s,%s,%s) ON CONFLICT (code) DO NOTHING",
        (example_code, sheet["glyph_trace"], sheet["ink_balance"], body.orientation.value),
    )
    conn.execute(
        "INSERT INTO shift_verifications(verification_ref,issue_ref,shift_code,"
        "rubbing_code,orientation,example_code,recorded_by) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *",
        (body.verification_ref, body.issue_ref, code, issue["rubbing_code"],
         body.orientation.value, example_code, actor),
    )
    conn.execute(
        "UPDATE paper_issues SET status='verified' WHERE issue_ref=%s",
        (body.issue_ref,),
    )

    # 晚到记录补进教样后：已领的照验（上面已落账），空席按新教样重挑。
    recompute_plan(conn, code)
    return detail(conn, code)
