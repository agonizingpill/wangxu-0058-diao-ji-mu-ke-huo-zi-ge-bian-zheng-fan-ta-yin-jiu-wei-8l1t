"""End-to-end rehearsal for the three-seat shift selection task.

Runs against a real PostgreSQL database (DATABASE_URL):

1. Build a chest with eight plates and a pool of never-issued rubbings, using
   the real rubbing intake validation and the shared n-gram model.
2. Open a three-seat shift and print the Pareto / worst-value selection trace.
3. Issue two sheets through the one-sheet-per-call policy interface.
4. Deliver a late verification record with its physical orientation; it is
   appended to 教样 and the last empty seat is re-selected under the new model.
5. Issue the final seat and print the shift state.
6. Build a second chest and fire six concurrent auto-issue calls at a fresh
   shift to prove two submitters share exactly the three seats.

All demo codes use the SANXI / CONC namespaces and the run is idempotent:
previous demo rows are removed in foreign-key order first.

Usage:
    DATABASE_URL=... PROJECT_ID=... JWT_SECRET=... \
        /opt/solo2611/python/bin/python -m scripts.demo_shift
"""
import threading

from core.db import transaction
from core.errors import DomainError
from core.passwords import encode_password
from domain import shift_verification as svc
from domain.rubbings import RubbingInput, register as register_rubbing

CHEST_MAIN = "CHEST-SANXI-01"
SHIFT_MAIN = "SHIFT-SANXI-01"
CHEST_CONC = "CHEST-CONC-01"
SHIFT_CONC = "SHIFT-CONC-01"

MAIN_PLATES = [
    ("FRAME-S01", "PLATE-S01", "lnx>>k3r|sp+v2>>kl|sp+qx|zz", 0.40),
    ("FRAME-S02", "PLATE-S02", "qrm<<p7t|nk-w4<<tr|nk+bb|yy", -0.40),
    ("FRAME-S03", "PLATE-S03", "tt<<kk|nn+mm>>qq|rr+ss|xx", 0.10),
    ("FRAME-S04", "PLATE-S04", "zz99|aa88++bb77--cc66||dd", 0.90),
    ("FRAME-S05", "PLATE-S05", "m1n2>>p3q4|r5s6+t7u8|v9w0", -0.80),
    ("FRAME-S06", "PLATE-S06", "ab<<cd|ef>>gh+ij|kl|mn", 0.05),
    ("FRAME-S07", "PLATE-S07", "hk77>>pp22|yy33<<qq44|ww", 0.55),
    ("FRAME-S08", "PLATE-S08", "vv--ww==xx++yy||zzab", 0.0),
]

CONC_PLATES = [
    ("FRAME-C01", "PLATE-C01", "conc1>>aa|bb<<cc+dd|ee", 0.2),
    ("FRAME-C02", "PLATE-C02", "conc2<<ff|gg>>hh+ii|jj", -0.2),
    ("FRAME-C03", "PLATE-C03", "conc3>>kk|ll<<mm+nn|oo", 0.3),
    ("FRAME-C04", "PLATE-C04", "conc4<<pp|qq>>rr+ss|tt", -0.3),
    ("FRAME-C05", "PLATE-C05", "conc5>>uu|vv<<ww+xx|yy", 0.4),
    ("FRAME-C06", "PLATE-C06", "conc6<<zz|ab>>cd+ef|gh", -0.4),
]


def ensure_users(conn):
    for username, role in (("operator2", "operator"), ("operator3", "operator")):
        conn.execute(
            "INSERT INTO users(username,password,role) VALUES (%s,%s,%s) "
            "ON CONFLICT (username) DO NOTHING",
            (username, encode_password(f"{username}-demo"), role),
        )


def cleanup(conn):
    conn.execute("DELETE FROM shift_verifications WHERE shift_code IN (%s,%s)",
                 (SHIFT_MAIN, SHIFT_CONC))
    conn.execute("DELETE FROM shift_plans WHERE shift_code IN (%s,%s)",
                 (SHIFT_MAIN, SHIFT_CONC))
    conn.execute("DELETE FROM paper_issues WHERE shift_code IN (%s,%s)",
                 (SHIFT_MAIN, SHIFT_CONC))
    conn.execute("DELETE FROM reading_exemplars WHERE code LIKE 'LATE-ISS-S%'")
    conn.execute("DELETE FROM edge_rubbings WHERE code LIKE 'RUB-S-%' OR code LIKE 'RUB-C-%'")
    conn.execute("DELETE FROM wood_type_frames WHERE code LIKE 'FRAME-S%' OR code LIKE 'FRAME-C%'")
    conn.execute("DELETE FROM type_chests WHERE code IN (%s,%s)", (CHEST_MAIN, CHEST_CONC))


def build_world(conn, chest, plates, rub_prefix):
    wax = "WAX-" + chest.removeprefix("CHEST-").split("-")[0]
    conn.execute(
        "INSERT INTO type_chests(code,label,wax_ref) VALUES (%s,%s,%s) "
        "ON CONFLICT (code) DO NOTHING",
        (chest, "三席配纸演练木匣", wax),
    )
    for frame_code, marker, trace, balance in plates:
        conn.execute(
            "INSERT INTO wood_type_frames(code,chest_code,plate_marker,locked_direction) "
            "VALUES (%s,%s,%s,'unset') ON CONFLICT (code) DO NOTHING",
            (frame_code, chest, marker),
        )
        rub_code = f"RUB-{rub_prefix}-{marker[-2:]}"
        register_rubbing(
            conn, frame_code,
            RubbingInput(code=rub_code, plate_marker=marker,
                         sheet_ref=f"SHEET-{rub_code}",
                         glyph_trace=trace, ink_balance=balance),
            "operator",
        )


def brief_order(o):
    return (f"单[{o['order_id']}] risk={o['risk']:.6f} novelty={o['novelty']:2d} "
            f"unseen种数={len(o['unseen_fragments'])}")


def print_trace(evaluation, title):
    print(f"\n===== {title} =====")
    d = evaluation["selection"]
    print(f"教样 {evaluation['training_rows']} 例 / n-gram 词项 {evaluation['ngram_terms']}；"
          f"候选单 {len(d['orders'])} 个；最差风险 {d['worst_risk']:.6f}，"
          f"最差新颖片段数 {d['worst_novelty']}")
    print(f"Pareto 存活 {len(d['survivor_order_ids'])} 个；"
          f"过双最差短名单 {len(d['shortlist_order_ids'])} 个：{d['shortlist_order_ids']}")
    for o in d["orders"]:
        if o["chosen"] or o["shortlisted"] or not o["dominated"]:
            flags = []
            if o["dominated"]:
                flags.append(f"被{len(o['dominated_by'])}单支配划掉")
            if o["shortlisted"]:
                flags.append("两项都好过最差")
            if o["chosen"]:
                flags.append("★最终选中")
            print("  " + brief_order(o) + ("  " + "，".join(flags) if flags else ""))
    print(f"→ 挑选规则池: {d['pick_pool']}")
    print(f"→ 选中整单: {d['chosen_order_id']}")
    print(f"→ 逐张配发顺序: {evaluation['completion_codes']}")


def run_main_scenario():
    with transaction() as conn:
        cleanup(conn)
        ensure_users(conn)
        build_world(conn, CHEST_MAIN, MAIN_PLATES, "S")

        svc.create_shift(conn, svc.ShiftInput(code=SHIFT_MAIN), "operator")
        evaluation = svc.evaluate(conn, SHIFT_MAIN)
        print_trace(evaluation, "初始教样下的全部候选单（仅列存活/短名单/选中）")

        r1 = svc.issue_paper(conn, SHIFT_MAIN,
                             svc.PaperIssueInput(issue_ref="ISS-S01"), "operator")
        r2 = svc.issue_paper(conn, SHIFT_MAIN,
                             svc.PaperIssueInput(issue_ref="ISS-S02"), "operator2")
        print("\n--- 领纸接口每次发一张：已领两张（算入三席）---")
        for issue in (r1["last_issue"], r2["last_issue"]):
            print(f"  席 {issue['seat_no']}: {issue['issue_ref']} -> "
                  f"{issue['rubbing_code']} / {issue['plate_marker']} "
                  f"领用人={issue['issued_by']}")

        late = svc.record_verification(
            conn, SHIFT_MAIN,
            svc.VerificationInput(verification_ref="VER-S01", issue_ref="ISS-S01",
                                  orientation="mirrored"),
            "admin",
        )
        new_plan = late["plan"]
        print("\n--- 晚到验纸记录按实物方向(mirrored)补进教样，空席按新教样重挑 ---")
        print(f"  教样摘要变更为 {new_plan['training_digest'][:16]}…；"
              f"重挑的末席配纸: {new_plan['completion']}")
        print(f"  新教样下选中整单: {new_plan['chosen_order']['member_codes']}")

        svc.issue_paper(conn, SHIFT_MAIN,
                         svc.PaperIssueInput(issue_ref="ISS-S03"), "operator")
        final = svc.detail(conn, SHIFT_MAIN)
        print("\n--- 班次最终状态（三席配满）---")
        for issue in final["issues"]:
            ver = next((v for v in final["verifications"]
                        if v["issue_ref"] == issue["issue_ref"]), None)
            print(f"  席 {issue['seat_no']}: {issue['rubbing_code']} / "
                  f"{issue['plate_marker']} 领纸状态={issue['status']}"
                  f" 实物验向={ver['orientation'] if ver else '-'}")
        total_examples = conn.execute(
            "SELECT count(*) AS c FROM reading_exemplars").fetchone()["c"]
        print(f"  教样总数（含晚到记录）: {total_examples}")


def run_concurrency():
    print("\n===== 并发提交试验：6 个并发领纸请求（operator/operator2）共用 3 席 =====")
    with transaction() as conn:
        build_world(conn, CHEST_CONC, CONC_PLATES, "C")
        svc.create_shift(conn, svc.ShiftInput(code=SHIFT_CONC), "operator")

    outcomes = []

    def worker(index: int):
        actor = "operator" if index % 2 else "operator2"
        try:
            with transaction() as conn:
                view = svc.issue_paper(
                    conn, SHIFT_CONC,
                    svc.PaperIssueInput(issue_ref=f"ISS-C{index:02d}"), actor)
            outcomes.append((index, actor, "ok", view["last_issue"]["seat_no"],
                             view["last_issue"]["rubbing_code"]))
        except DomainError as exc:
            outcomes.append((index, actor, f"409:{exc.detail}", None, None))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(1, 7)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    for index, actor, status, seat, code in sorted(outcomes):
        print(f"  请求{index}（{actor}）: {status} seat={seat} sheet={code}")

    with transaction() as conn:
        issues = svc.issues_for(conn, SHIFT_CONC)
        print(f"  实际落账领纸数: {len(issues)}；席位: {sorted(i['seat_no'] for i in issues)}；"
              f"每牌一张: {len({i['plate_marker'] for i in issues}) == len(issues)}")
        assert len(issues) == 3, "concurrent submissions must share exactly three seats"
        assert len({i["plate_marker"] for i in issues}) == 3
        successes = [o for o in outcomes if o[2] == "ok"]
        assert len(successes) == 3
        assert all(o[2].startswith("409") for o in outcomes if o[2] != "ok")
    print("并发断言通过：两人同时提交也共用三席。")


def main():
    run_main_scenario()
    run_concurrency()
    print("\n演练完成。")


if __name__ == "__main__":
    main()
