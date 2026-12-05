"""Three-seat shift paper issuance and two-objective order selection."""
from fastapi import APIRouter, Depends

from core.access import allow
from core.db import transaction
from domain.shift_verification import (
    PaperIssueInput,
    ShiftInput,
    VerificationInput,
    create_shift,
    detail,
    evaluate,
    get_issue,
    issue_paper,
    list_shifts,
    recompute_plan,
    record_verification,
)

router = APIRouter(tags=["Three-seat verification shifts"])


@router.post("/shifts", status_code=201)
def open_shift(body: ShiftInput, actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return create_shift(conn, body, actor["username"])


@router.get("/shifts")
def shifts(_actor=Depends(allow())):
    with transaction() as conn:
        return list_shifts(conn)


@router.get("/shifts/{code}")
def see_shift(code: str, _actor=Depends(allow())):
    with transaction() as conn:
        return detail(conn, code)


@router.get("/shifts/{code}/orders")
def order_evaluation(code: str, _actor=Depends(allow())):
    with transaction() as conn:
        return evaluate(conn, code)


@router.post("/shifts/{code}/plan")
def replan(code: str, _actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return recompute_plan(conn, code)


@router.post("/shifts/{code}/paper-issues", status_code=201)
def issue_one(code: str, body: PaperIssueInput,
              actor=Depends(allow("operator", "admin"))):
    """领纸接口：每次只发一张；未指定拓纸时按当前所选整单自动配一张。"""
    with transaction() as conn:
        return issue_paper(conn, code, body, actor["username"])


@router.get("/paper-issues/{issue_ref}")
def inspect_issue(issue_ref: str, _actor=Depends(allow())):
    with transaction() as conn:
        return get_issue(conn, issue_ref)


@router.post("/shifts/{code}/verifications", status_code=201)
def verify_record(code: str, body: VerificationInput,
                  actor=Depends(allow("operator", "admin"))):
    with transaction() as conn:
        return record_verification(conn, code, body, actor["username"])
