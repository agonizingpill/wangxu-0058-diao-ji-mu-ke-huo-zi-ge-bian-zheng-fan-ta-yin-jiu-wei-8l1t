"""Tests for the three-seat order policy and the shared n-gram model scoring."""
import pytest

from core.errors import DomainError
from domain.shift_selection import (
    OrderEvaluation,
    build_selection,
    char_fragments,
    enumerate_orders,
    resolve_policy,
    unseen_fragments,
)


def mirrored(trace: str) -> str:
    return trace[::-1].translate(str.maketrans("><", "<>"))


def teaching_world():
    """36 synthetic 教样 rows with >=8 per direction, same generator as seed."""
    rows = []
    for i in range(18):
        trace = f"lnx>>k{i % 7}r|sp+v{i % 5}>>kl|sp"
        balance = 0.37 + (i % 6) * 0.055
        rows.append({"code": f"EDGE-F-{i:02d}", "glyph_trace": trace,
                     "ink_balance": balance, "orientation": "forward"})
        rows.append({"code": f"EDGE-M-{i:02d}", "glyph_trace": mirrored(trace),
                     "ink_balance": -balance, "orientation": "mirrored"})
    return rows


def sheet(code, plate, trace, balance=0.2):
    return {"code": code, "plate_marker": plate, "frame_code": f"FRAME-{plate}",
            "glyph_trace": trace, "ink_balance": balance}


# ---------------------------------------------------------------------------
# Fragment extraction
# ---------------------------------------------------------------------------

def test_char_fragments_match_sklearn_char_analyzer():
    from sklearn.feature_extraction.text import TfidfVectorizer

    trace = "lnx>>k3r|sp+v2>>kl|sp"
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4),
                          lowercase=False, sublinear_tf=True)
    vec.fit([trace, mirrored(trace)])
    analyzer_terms = set(vec.build_analyzer()(trace))
    assert char_fragments(trace) == analyzer_terms
    assert all(2 <= len(frag) <= 4 for frag in char_fragments(trace))


def test_unseen_fragments_counts_only_unknown_types():
    vocab = {"ln", "nx", "x>", ">>", ">k", "k3"}
    traces = ["lnx>>k3", "zzqqww"]
    unseen = unseen_fragments(traces, vocab)
    assert "zz" in unseen and "zq" in unseen
    assert "ln" not in unseen and ">>" not in unseen
    # Union over the whole order: duplicate fragments count once.
    assert len(unseen) == len(set().union(*(char_fragments(t) for t in traces)) - vocab)


# ---------------------------------------------------------------------------
# Enumeration constraints
# ---------------------------------------------------------------------------

def test_enumerate_fills_three_seats_one_per_plate():
    fixed = []
    candidates = [
        sheet("R1", "P-A", "aaa>>bb|cc"),
        sheet("R2", "P-A", "ddd<<ee|ff"),   # same plate as R1 -> never together
        sheet("R3", "P-B", "ggg++hh|ii"),
        sheet("R4", "P-C", "jjj--kk|ll"),
    ]
    orders = enumerate_orders(fixed, candidates, seat_count=3)
    assert orders
    for order in orders:
        codes = [s["code"] for s in order]
        assert len(codes) == 3 and len(set(codes)) == 3
        plates = [s["plate_marker"] for s in order]
        assert len(set(plates)) == 3
        assert "R2" not in codes or "R1" not in codes


def test_enumerate_counts_issued_sheets_and_skips_their_plates():
    fixed = [sheet("R0", "P-A", "zzz>>yy|xx")]
    candidates = [
        sheet("R1", "P-A", "aaa>>bb|cc"),   # plate occupied by fixed
        sheet("R2", "P-B", "ddd<<ee|ff"),
        sheet("R3", "P-C", "ggg++hh|ii"),
    ]
    orders = enumerate_orders(fixed, candidates, seat_count=3)
    assert len(orders) == 1
    members = orders[0]
    assert [s["code"] for s in members] == ["R0", "R2", "R3"]


def test_enumerate_maximal_fill_when_plates_short():
    fixed = []
    candidates = [sheet("R1", "P-A", "aaa>>bb|cc"), sheet("R2", "P-A", "ddd<<ee|ff")]
    orders = enumerate_orders(fixed, candidates, seat_count=3)
    # Only one distinct plate: maximal fill is one sheet per order; either
    # sheet on that plate is a distinct candidate order for the policy.
    assert len(orders) == 2
    assert all(len(order) == 1 and order[0]["plate_marker"] == "P-A" for order in orders)


def test_enumerate_full_shift_returns_fixed_only():
    fixed = [sheet(f"R{i}", f"P-{i}", f"trace{i}>>ab|cd") for i in range(3)]
    candidates = [sheet("RX", "P-X", "xxxx>>yy|zz")]
    orders = enumerate_orders(fixed, candidates, seat_count=3)
    assert orders == [tuple(fixed)]


# ---------------------------------------------------------------------------
# Policy: Pareto pruning + worst-value filter + deterministic pick
# ---------------------------------------------------------------------------

def ev(oid, risk, novelty):
    return OrderEvaluation(order_id=oid, member_codes=(oid,), plate_markers=(oid,),
                           risk=risk, novelty=novelty)


def test_dominated_order_is_crossed_out():
    orders = [ev("A", 1.0, 5), ev("B", 0.8, 5), ev("C", 0.9, 6)]
    decision = resolve_policy(orders)
    by_id = {o.order_id: o for o in decision.orders}
    # Both B and C are no-worse-than-A on both metrics and win on one, so A is
    # crossed out by either dominator.
    assert set(by_id["A"].dominated_by) == {"B", "C"}
    assert "A" not in decision.survivor_ids
    assert set(decision.survivor_ids) == {"B", "C"}


def test_no_worse_both_and_win_one_is_required_for_dominance():
    # Equal on both metrics: neither crosses the other out.
    decision = resolve_policy([ev("A", 1.0, 3), ev("B", 1.0, 3)])
    assert decision.survivor_ids == ["A", "B"]
    assert decision.chosen.order_id == "A"  # stable order id tie-break


def test_worst_value_filter_and_pick():
    orders = [
        ev("worst-risk", 9.0, 10),   # worst risk, best novelty -> survives Pareto
        ev("worst-novel", 0.1, 0),  # best risk, worst novelty -> survives Pareto
        ev("middle", 1.0, 4),       # dominated by none? check below
        ev("good", 0.5, 8),         # dominates middle
    ]
    decision = resolve_policy(orders)
    assert decision.worst_risk == pytest.approx(9.0)
    assert decision.worst_novelty == 0
    # "good" dominates "middle" (0.5<=1.0, 8>=4 and strict both) -> middle crossed.
    by_id = {o.order_id: o for o in decision.orders}
    assert by_id["middle"].dominated_by
    # Shortlist = survivors strictly better than BOTH worsts:
    # worst-risk has risk==worst -> fails risk strict; worst-novel has nov==worst.
    # good: risk 0.5 < 9 and novelty 8 > 0 -> shortlisted.
    assert decision.shortlist_ids == ["good"]
    assert decision.chosen.order_id == "good"
    assert decision.pick_pool == "both-better-than-worst"


def test_shortlist_pick_uses_lowest_risk_among_mutually_nondominated():
    orders = [
        ev("worst", 10.0, 0),    # defines both worst values, dominated by all
        ev("high-novel", 2.0, 8),  # Pareto front: worse risk, better novelty
        ev("low-risk", 1.0, 5),    # Pareto front: better risk, worse novelty
    ]
    decision = resolve_policy(orders)
    assert set(decision.shortlist_ids) == {"high-novel", "low-risk"}
    # Primary objective order: smallest total probability margin wins.
    assert decision.chosen.order_id == "low-risk"
    assert decision.pick_pool == "both-better-than-worst"


def test_empty_orders_rejected():
    with pytest.raises(DomainError):
        resolve_policy([])


# ---------------------------------------------------------------------------
# End-to-end scoring against the real shared model
# ---------------------------------------------------------------------------

def test_build_selection_runs_full_pipeline_and_is_deterministic():
    exemplars = teaching_world()
    candidates = [
        sheet("C1", "PLATE-1", "lnx>>k3r|sp+v2>>kl|sp+qx|zz", 0.4),
        sheet("C2", "PLATE-2", "qrm<<p7t|nk-w4<<tr|nk+bb|yy", -0.4),
        sheet("C3", "PLATE-3", "tt<<kk|nn+mm>>qq|rr+ss|xx", 0.1),
        sheet("C4", "PLATE-1", "lnx>>k0r|sp+v0>>kl|sp", 0.37),  # same plate as C1
        sheet("C5", "PLATE-4", "zz99|aa88++bb77--cc66", 0.9),
    ]
    first = build_selection([], candidates, exemplars)
    second = build_selection([], candidates, exemplars)
    assert first["chosen_order"]["order_id"] == second["chosen_order"]["order_id"]
    chosen = first["chosen_order"]
    assert len(chosen["member_codes"]) == 3
    assert len(set(chosen["plate_markers"])) == 3
    # The chosen order is flagged and appears in the evaluated orders.
    assert any(o["chosen"] for o in first["selection"]["orders"])
    # Metrics are finite and margins are probabilities differences in [0,1].
    for order in first["selection"]["orders"]:
        assert 0.0 <= order["risk"] <= 3.0
        assert order["novelty"] >= 0
        for margin in order["margins"].values():
            assert 0.0 <= margin <= 1.0
    # The completion sequence is exactly the chosen new sheets (no fixed).
    assert first["completion_codes"] == chosen["member_codes"]


def test_build_selection_requires_eight_per_side():
    exemplars = teaching_world()[:10]  # only 5 forward rows (first five are F)
    with pytest.raises(DomainError, match="Eight witness"):
        build_selection([], [sheet("C1", "P1", "abc>>def|ghi")], exemplars)


def test_fixed_sheets_are_included_in_whole_order_metrics():
    exemplars = teaching_world()
    fixed = [sheet("F0", "PLATE-F", "lnx>>k0r|sp+v0>>kl|sp", 0.37)]
    candidates = [sheet("C1", "PLATE-1", "zz99|aa88++bb77--cc66", 0.9)]
    selection = build_selection(fixed, candidates, exemplars)
    chosen = selection["chosen_order"]
    assert chosen["member_codes"][0] == "F0"
    assert selection["filled_seats"] == 1
    assert selection["empty_seats"] == 2  # only one plate-distinct candidate -> maximal fill 1
    # With one candidate and two empty seats but one available plate, the only
    # feasible full order is F0 + C1 (maximal fill).
    assert len(selection["selection"]["orders"]) == 1
