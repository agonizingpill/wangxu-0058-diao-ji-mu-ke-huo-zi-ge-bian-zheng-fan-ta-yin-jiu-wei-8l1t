"""State-machine tests for shifts, one-sheet issuance and late verification.

Driven through the real domain functions with the in-memory FakeConn, mirroring
the offline test convention of the sibling task snapshot.
"""
import pytest

from core.errors import DomainError
from domain import shift_verification as svc
from tests.fake_shift_db import FakeConn


def mirrored(trace: str) -> str:
    return trace[::-1].translate(str.maketrans("><", "<>"))


def seed_exemplars(conn: FakeConn) -> None:
    for i in range(18):
        trace = f"lnx>>k{i % 7}r|sp+v{i % 5}>>kl|sp"
        balance = 0.37 + (i % 6) * 0.055
        conn.tables["reading_exemplars"].append(
            {"code": f"EDGE-F-{i:02d}", "glyph_trace": trace,
             "ink_balance": balance, "orientation": "forward"})
        conn.tables["reading_exemplars"].append(
            {"code": f"EDGE-M-{i:02d}", "glyph_trace": mirrored(trace),
             "ink_balance": -balance, "orientation": "mirrored"})


def add_rubbing(conn, code, plate, trace, balance=0.2):
    conn.tables["edge_rubbings"].append({
        "code": code, "frame_code": f"FRAME-{plate}", "plate_marker": plate,
        "glyph_trace": trace, "ink_balance": balance,
        "sheet_ref": f"SHEET-{code}", "captured_by": "operator", "created_at": "NOW"})


def world_with_pool():
    conn = FakeConn()
    seed_exemplars(conn)
    pool = [
        ("RUB-1", "PLATE-1", "lnx>>k3r|sp+v2>>kl|sp+qx|zz", 0.40),
        ("RUB-2", "PLATE-2", "qrm<<p7t|nk-w4<<tr|nk+bb|yy", -0.40),
        ("RUB-3", "PLATE-3", "tt<<kk|nn+mm>>qq|rr+ss|xx", 0.10),
        ("RUB-4", "PLATE-4", "zz99|aa88++bb77--cc66||dd", 0.90),
        ("RUB-5", "PLATE-5", "m1n2>>p3q4|r5s6+t7u8|v9w0", -0.80),
        ("RUB-6", "PLATE-6", "ab<<cd|ef>>gh+ij|kl", 0.05),
        ("RUB-7", "PLATE-1", "same-plate-as-r1>>xx|yy+zz|ww", 0.30),
    ]
    for code, plate, trace, balance in pool:
        add_rubbing(conn, code, plate, trace, balance)
    return conn


def open_shift(conn, code="SHIFT-1", actor="operator"):
    return svc.create_shift(conn, svc.ShiftInput(code=code), actor)


def auto_issue(conn, shift, ref, actor="operator"):
    return svc.issue_paper(conn, shift, svc.PaperIssueInput(issue_ref=ref), actor)


def test_create_shift_and_policy_auto_issues_exactly_three_shared_seats():
    conn = world_with_pool()
    view = open_shift(conn)
    assert view["code"] == "SHIFT-1"
    assert view["plan"] is None and view["issues"] == []

    evaluation = svc.evaluate(conn, "SHIFT-1")
    chosen_codes = evaluation["chosen_order"]["member_codes"]
    chosen_plates = evaluation["chosen_order"]["plate_markers"]
    assert len(chosen_codes) == 3
    assert len(set(chosen_plates)) == 3
    assert evaluation["completion_codes"] == chosen_codes

    first = auto_issue(conn, "SHIFT-1", "ISS-1")
    assert first["last_issue"]["rubbing_code"] == chosen_codes[0]
    assert first["last_issue"]["seat_no"] == 1
    assert first["dispensed"] == "policy"

    second = auto_issue(conn, "SHIFT-1", "ISS-2", actor="operator2")
    assert second["last_issue"]["rubbing_code"] == chosen_codes[1]
    assert second["last_issue"]["seat_no"] == 2

    third = auto_issue(conn, "SHIFT-1", "ISS-3", actor="operator")
    assert third["last_issue"]["rubbing_code"] == chosen_codes[2]
    assert third["last_issue"]["seat_no"] == 3

    issues = conn.tables["paper_issues"]
    assert len(issues) == 3
    assert {i["seat_no"] for i in issues} == {1, 2, 3}
    assert len({i["plate_marker"] for i in issues}) == 3
    # The stored plan is the chosen 单 executed one sheet per call.
    plan = conn.tables["shift_plans"][0]
    assert plan["completion"] == chosen_codes

    with pytest.raises(DomainError, match="three verification seats"):
        auto_issue(conn, "SHIFT-1", "ISS-4")


def test_explicit_issue_validates_plate_pool_and_replays_ref():
    conn = world_with_pool()
    open_shift(conn)

    ok = svc.issue_paper(
        conn, "SHIFT-1",
        svc.PaperIssueInput(issue_ref="ISS-A", rubbing_code="RUB-1"), "operator")
    assert ok["last_issue"]["seat_no"] == 1
    assert ok["dispensed"] == "requested"

    # Second sheet on the same plate is rejected (每牌至多一张).
    with pytest.raises(DomainError, match="At most one sheet per plate"):
        svc.issue_paper(
            conn, "SHIFT-1",
            svc.PaperIssueInput(issue_ref="ISS-B", rubbing_code="RUB-7"), "operator")

    # A different sheet on a free plate is accepted and occupies seat 2.
    svc.issue_paper(
        conn, "SHIFT-1",
        svc.PaperIssueInput(issue_ref="ISS-C", rubbing_code="RUB-3"), "operator2")
    assert [i["seat_no"] for i in conn.tables["paper_issues"]] == [1, 2]

    # Replaying the same issue reference reads back the saved result.
    replay = svc.issue_paper(
        conn, "SHIFT-1",
        svc.PaperIssueInput(issue_ref="ISS-A", rubbing_code="RUB-1"), "operator")
    assert replay["replayed"] is True
    assert len(conn.tables["paper_issues"]) == 2

    # The same rubbing cannot be issued again under a new reference.
    with pytest.raises(DomainError, match="already been issued or verified"):
        svc.issue_paper(
            conn, "SHIFT-1",
            svc.PaperIssueInput(issue_ref="ISS-D", rubbing_code="RUB-1"), "operator")

    # Unknown rubbing is a 404 from the rubbing lookup.
    with pytest.raises(DomainError, match="Rubbing sheet not found"):
        svc.issue_paper(
            conn, "SHIFT-1",
            svc.PaperIssueInput(issue_ref="ISS-E", rubbing_code="RUB-NOPE"), "operator")


def test_late_verification_joins_teaching_samples_and_reselects_empty_seat():
    conn = world_with_pool()
    open_shift(conn)
    # Issue only two sheets: one seat stays empty for the new-teaching re-pick.
    auto_issue(conn, "SHIFT-1", "ISS-1")
    auto_issue(conn, "SHIFT-1", "ISS-2")
    assert len(conn.tables["paper_issues"]) == 2
    digest_before = conn.tables["shift_plans"][0]["training_digest"]
    training_before = len(conn.tables["reading_exemplars"])

    view = svc.record_verification(
        conn, "SHIFT-1",
        svc.VerificationInput(
            verification_ref="VER-1", issue_ref="ISS-1",
            orientation="mirrored"),
        "operator")

    assert len(conn.tables["shift_verifications"]) == 1
    record = conn.tables["shift_verifications"][0]
    assert record["orientation"] == "mirrored"
    assert record["example_code"] == "LATE-ISS-1"
    issue_one = next(i for i in conn.tables["paper_issues"] if i["issue_ref"] == "ISS-1")
    assert issue_one["status"] == "verified"

    # The late record was appended to 教样 under the physical orientation.
    new_example = next(e for e in conn.tables["reading_exemplars"]
                       if e["code"] == "LATE-ISS-1")
    source_sheet = next(r for r in conn.tables["edge_rubbings"]
                        if r["code"] == issue_one["rubbing_code"])
    assert new_example["glyph_trace"] == source_sheet["glyph_trace"]
    assert new_example["ink_balance"] == source_sheet["ink_balance"]
    assert new_example["orientation"] == "mirrored"
    assert len(conn.tables["reading_exemplars"]) == training_before + 1

    # The plan for the remaining empty seat was recomputed against the new 教样.
    plan = conn.tables["shift_plans"][0]
    assert plan["training_digest"] != digest_before
    assert len(view["plan"]["completion"]) == 1
    issued_rubbing_codes = {i["rubbing_code"] for i in conn.tables["paper_issues"]}
    assert view["plan"]["completion"][0] not in issued_rubbing_codes

    # The empty seat is now filled by one policy call under the new teaching set.
    third = auto_issue(conn, "SHIFT-1", "ISS-3")
    assert third["last_issue"]["seat_no"] == 3
    assert len(conn.tables["paper_issues"]) == 3

    # Retrying the verification record is idempotent: no duplicate teaching row.
    svc.record_verification(
        conn, "SHIFT-1",
        svc.VerificationInput(
            verification_ref="VER-1", issue_ref="ISS-1",
            orientation="mirrored"),
        "operator")
    assert len(conn.tables["shift_verifications"]) == 1
    assert len([e for e in conn.tables["reading_exemplars"] if e["code"] == "LATE-ISS-1"]) == 1


def test_verification_requires_existing_issue_and_matching_shift():
    conn = world_with_pool()
    open_shift(conn)
    with pytest.raises(DomainError, match="Paper issue not found"):
        svc.record_verification(
            conn, "SHIFT-1",
            svc.VerificationInput(verification_ref="VER-X", issue_ref="ISS-MISSING",
                                  orientation="forward"),
            "operator")

    # A second shift cannot verify the first shift's issue.
    open_shift(conn, code="SHIFT-2", actor="operator2")
    auto_issue(conn, "SHIFT-1", "ISS-1")
    with pytest.raises(DomainError, match="another shift"):
        svc.record_verification(
            conn, "SHIFT-2",
            svc.VerificationInput(verification_ref="VER-2", issue_ref="ISS-1",
                                    orientation="forward"),
            "operator2")


def test_evaluation_payload_exposes_full_pareto_trace():
    conn = world_with_pool()
    open_shift(conn)
    result = svc.evaluate(conn, "SHIFT-1")
    assert result["seat_count"] == 3
    assert result["training_rows"] == 36
    decision = result["selection"]
    assert decision["chosen_order_id"] == result["chosen_order"]["order_id"]
    for order in decision["orders"]:
        assert set(order) >= {"order_id", "risk", "novelty", "dominated_by",
                             "shortlisted", "chosen", "unseen_fragments"}
    # Exactly one chosen order.
    assert sum(1 for o in decision["orders"] if o["chosen"]) == 1
    # Every survivor is in survivor ids; the chosen is a survivor.
    assert result["chosen_order"]["order_id"] in decision["survivor_order_ids"]
