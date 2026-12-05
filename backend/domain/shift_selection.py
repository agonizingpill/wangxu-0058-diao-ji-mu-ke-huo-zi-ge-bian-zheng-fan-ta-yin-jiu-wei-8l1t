"""Three-seat verification-shift order selection policy.

A workshop shift verifies exactly three rubbing sheets (``SEAT_COUNT`` 三席).
The paper interface issues one sheet per call; sheets already issued count
toward the three seats, and the remaining seats are filled from rubbings that
have never been issued and never physically verified, with at most one sheet
per plate (每牌至多一张).

Every candidate 整单 (a complete order of at most three sheets, already-issued
sheets included) is scored with the same 2–4 character n-gram TF-IDF plus
signed ink-balance logistic model used by :mod:`domain.ngram_model`, retrained
on the current 教样 (``reading_exemplars``):

* ``risk``    — sum over the order of ``|P(forward) - P(mirrored)|``; smaller
                is better (整单正反概率差的绝对值之和越小越好).
* ``novelty`` — number of distinct 2–4 char lattice fragments in the order
                that the teaching samples have never seen; larger is better
                (教样没见过的二至四字符格痕片段种数越多越好).

Selection follows the workshop rule verbatim:

1. Fill as many of the three seats as the eligible plate-distinct pool allows.
2. Cross out every order dominated by another order that is no worse on both
   metrics and strictly better on at least one (另一单两项都不差还赢一项，就划掉这单).
3. Among the survivors, keep orders that are strictly better than the worst
   candidate value on BOTH metrics (两项都好过各自最差值).
4. Pick deterministically from that shortlist — lowest risk first, then highest
   novelty, then stable order id. If the shortlist is empty the Pareto
   survivors are used instead.
"""
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Sequence

from core.errors import DomainError
from domain.ngram_model import direction_margins, fit_direction_model

SEAT_COUNT = 3
NGRAM_MIN = 2
NGRAM_MAX = 4
EPS = 1e-12


# ---------------------------------------------------------------------------
# Fragment helpers (the exact character n-gram surface of the TF-IDF model)
# ---------------------------------------------------------------------------

def char_fragments(trace: str, n_min: int = NGRAM_MIN, n_max: int = NGRAM_MAX) -> set[str]:
    """All contiguous character n-grams of lengths 2..4 of one lattice trace.

    This mirrors scikit-learn's ``analyzer="char"`` extraction with
    ``lowercase=False``, so the fragment types match ``TfidfVectorizer``'s
    vocabulary keys exactly.
    """
    fragments: set[str] = set()
    for n in range(n_min, n_max + 1):
        if len(trace) >= n:
            fragments.update(trace[i:i + n] for i in range(len(trace) - n + 1))
    return fragments


def unseen_fragments(traces: Sequence[str], teaching_vocabulary: set[str]) -> set[str]:
    """Distinct 2–4 char fragment types in ``traces`` absent from 教样."""
    seen: set[str] = set()
    for trace in traces:
        seen |= char_fragments(trace)
    return seen - set(teaching_vocabulary)


# ---------------------------------------------------------------------------
# Order evaluation and the dominance / worst-value policy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OrderEvaluation:
    """Both objective values for one candidate 整单."""

    order_id: str
    member_codes: tuple[str, ...]
    plate_markers: tuple[str, ...]
    risk: float
    novelty: int
    unseen: tuple[str, ...] = ()
    margins: tuple[tuple[str, float], ...] = ()
    dominated_by: tuple[str, ...] = ()
    shortlisted: bool = False
    chosen: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "member_codes": list(self.member_codes),
            "plate_markers": list(self.plate_markers),
            "risk": self.risk,
            "novelty": self.novelty,
            "unseen_fragments": list(self.unseen),
            "margins": dict(self.margins),
            "dominated_by": list(self.dominated_by),
            "dominated": bool(self.dominated_by),
            "shortlisted": self.shortlisted,
            "chosen": self.chosen,
        }


def _dominates(challenger: OrderEvaluation, incumbent: OrderEvaluation) -> bool:
    """True when ``challenger`` is no worse on both and wins on one."""
    return (
        challenger.risk <= incumbent.risk + EPS
        and challenger.novelty >= incumbent.novelty
        and (
            challenger.risk < incumbent.risk - EPS
            or challenger.novelty > incumbent.novelty
        )
    )


@dataclass
class SelectionDecision:
    orders: list[OrderEvaluation]
    worst_risk: float
    worst_novelty: int
    survivor_ids: list[str]
    shortlist_ids: list[str]
    chosen: OrderEvaluation | None
    pick_pool: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "worst_risk": self.worst_risk,
            "worst_novelty": self.worst_novelty,
            "survivor_order_ids": self.survivor_ids,
            "shortlist_order_ids": self.shortlist_ids,
            "pick_pool": self.pick_pool,
            "chosen_order_id": self.chosen.order_id if self.chosen else None,
            "orders": [order.to_dict() for order in self.orders],
            "chosen": self.chosen.to_dict() if self.chosen else None,
        }


def resolve_policy(orders: Sequence[OrderEvaluation]) -> SelectionDecision:
    """Apply Pareto pruning, the both-better-than-worst filter and the pick."""
    if not orders:
        raise DomainError(409, "No feasible verification order")

    dominated_by: dict[str, list[str]] = {}
    for order in orders:
        winners = [
            other.order_id
            for other in orders
            if other.order_id != order.order_id and _dominates(other, order)
        ]
        if winners:
            dominated_by[order.order_id] = winners

    survivors = [order for order in orders if order.order_id not in dominated_by]
    worst_risk = max(order.risk for order in orders)
    worst_novelty = min(order.novelty for order in orders)

    shortlist = [
        order
        for order in survivors
        if order.risk < worst_risk - EPS and order.novelty > worst_novelty
    ]
    pick_pool = "both-better-than-worst" if shortlist else "pareto-survivors"
    pool = shortlist or survivors
    chosen = min(pool, key=lambda o: (o.risk, -o.novelty, o.order_id))

    evaluated = [
        OrderEvaluation(
            order_id=order.order_id,
            member_codes=order.member_codes,
            plate_markers=order.plate_markers,
            risk=order.risk,
            novelty=order.novelty,
            unseen=order.unseen,
            margins=order.margins,
            dominated_by=tuple(dominated_by.get(order.order_id, ())),
            shortlisted=order.order_id in {o.order_id for o in shortlist},
            chosen=order.order_id == chosen.order_id,
        )
        for order in orders
    ]
    return SelectionDecision(
        orders=evaluated,
        worst_risk=worst_risk,
        worst_novelty=worst_novelty,
        survivor_ids=[o.order_id for o in survivors],
        shortlist_ids=[o.order_id for o in shortlist],
        chosen=next(o for o in evaluated if o.order_id == chosen.order_id),
        pick_pool=pick_pool,
    )


# ---------------------------------------------------------------------------
# Feasible order enumeration (three seats, at most one sheet per plate)
# ---------------------------------------------------------------------------

def enumerate_orders(
    fixed: Sequence[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    seat_count: int = SEAT_COUNT,
) -> list[tuple[dict[str, Any], ...]]:
    """Enumerate maximal-fill feasible full orders.

    ``fixed`` are sheets already issued to the shift (they count toward the
    seats and their plates are occupied). ``candidates`` are never-issued,
    never-verified rubbings. The result contains every way to fill the empty
    seats with plate-distinct candidate sheets; when fewer plate-distinct
    candidates exist than empty seats, the maximum possible number is used
    (尽量配满).
    """
    fixed = list(fixed)
    fixed_plates = {sheet["plate_marker"] for sheet in fixed}
    empty = seat_count - len(fixed)
    if empty <= 0:
        return [tuple(fixed)]

    pool = [
        sheet for sheet in candidates
        if sheet["plate_marker"] not in fixed_plates
    ]
    available_plates = {sheet["plate_marker"] for sheet in pool}
    fill = min(empty, len(available_plates), len(pool))
    if fill <= 0:
        return [tuple(fixed)]

    orders: list[tuple[dict[str, Any], ...]] = []
    for combo in combinations(pool, fill):
        if len({sheet["plate_marker"] for sheet in combo}) != fill:
            continue
        orders.append(tuple(fixed) + combo)
    return orders


# ---------------------------------------------------------------------------
# End-to-end scoring + selection over plain row dictionaries
# ---------------------------------------------------------------------------

def _order_id(members: Sequence[dict[str, Any]]) -> str:
    return "|".join(sheet["code"] for sheet in members)


def build_selection(
    fixed: Sequence[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    exemplars: Sequence[dict[str, Any]],
    seat_count: int = SEAT_COUNT,
) -> dict[str, Any]:
    """Train on the current 教样, score every feasible order and run policy."""
    exemplars = list(exemplars)
    for orientation in ("forward", "mirrored"):
        if sum(row["orientation"] == orientation for row in exemplars) < 8:
            raise DomainError(409, "Eight witness examples per rubbing side are required")

    vectorizer, model = fit_direction_model(exemplars)
    teaching_vocabulary = set(vectorizer.vocabulary_)

    orders_members = enumerate_orders(fixed, candidates, seat_count)
    scored_sheets = list(fixed) + [
        sheet for order in orders_members for sheet in order[len(fixed):]
    ]
    # De-duplicate sheets while preserving order for batch scoring.
    unique_sheets: dict[str, dict[str, Any]] = {}
    for sheet in scored_sheets:
        unique_sheets.setdefault(sheet["code"], sheet)
    margins = direction_margins(vectorizer, model, list(unique_sheets.values()))

    evaluations: list[OrderEvaluation] = []
    for members in orders_members:
        traces = [sheet["glyph_trace"] for sheet in members]
        unseen = unseen_fragments(traces, teaching_vocabulary)
        order_margins = tuple(
            (sheet["code"], margins[sheet["code"]]) for sheet in members
        )
        risk = sum(margin for _, margin in order_margins)
        evaluations.append(OrderEvaluation(
            order_id=_order_id(members),
            member_codes=tuple(sheet["code"] for sheet in members),
            plate_markers=tuple(sheet["plate_marker"] for sheet in members),
            risk=risk,
            novelty=len(unseen),
            unseen=tuple(sorted(unseen)),
            margins=order_margins,
        ))

    decision = resolve_policy(evaluations)
    fixed_codes = {sheet["code"] for sheet in fixed}
    chosen = decision.chosen
    completion = [code for code in chosen.member_codes if code not in fixed_codes]
    return {
        "seat_count": seat_count,
        "filled_seats": len(fixed),
        "empty_seats": max(0, seat_count - len(fixed)),
        "training_rows": len(exemplars),
        "ngram_terms": len(teaching_vocabulary),
        "selection": decision.to_dict(),
        "chosen_order": chosen.to_dict(),
        "completion_codes": completion,
    }
