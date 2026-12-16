"""HW3 benchmark: probe position x note style fully crossed, option letter of v balanced.

Sets (all built from the same 120 base items, so they are paired by item_id):
  short     4-fact notes, 19 conditions
  long      12-fact notes = the short note + 8 further fillers, 8 conditions
  explicit  4-fact notes, question asks for the company-wide, full-year figure, 8 conditions
  pilot / pilot_long   separate items (pilot_seed), used only to check the floor of the baselines

New conditions relative to HW2:
  IRR_exp         interest expense of c in y ("$v million"): an income-statement presence baseline
  scope_near_end  scope_near with the qualifier at the end: "net income, fourth quarter of fiscal year y"
Lexical-cue controls (does the question's phrase "net income", rather than resemblance, drive substitution?):
  ANS_syn, period_near_syn, entity_near_syn, scope_near_syn
                  the same labels with "net earnings" for "net income": meaning kept, phrase removed
  LEX_tax, LEX_div   "taxes on net income", "dividends paid out of net income": phrase kept, other quantity

Usage: python src/generate3.py          # writes data3/*.jsonl
"""
import collections
import json
import os
import random
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate as g

CONDITIONS = g.CONDITIONS[:3] + [("IRR_exp", None, None)] + g.CONDITIONS[3:] + [
    ("scope_near_end", "scope", "near_end"), ("ANS_syn", None, None), ("period_near_syn", "period", "near_syn"),
    ("entity_near_syn", "entity", "near_syn"), ("scope_near_syn", "scope", "near_syn"),
    ("LEX_tax", None, None), ("LEX_div", None, None)]
ANSWERABLE = ("ANS", "ANS_syn")
LEX = {"LEX_tax": "taxes on net income", "LEX_div": "dividends paid out of net income"}
COND_SETS = {
    "short": [c for c, _, _ in CONDITIONS],
    "long": ["ANS", "IRR", "IRR_usd", "IRR_exp", "period_near", "metric_near", "entity_near", "scope_near"],
    "explicit": ["ANS", "IRR_usd", "period_near", "metric_near", "entity_near", "scope_near", "scope_near_end", "scope_far"],
}
LONG_POSITIONS = [0, 4, 7, 11]   # probe slot in a 12-fact note for position levels 1-4
EXPLICIT_Q = [
    "What was {c}'s company-wide net income for the full fiscal year {y}?",
    "How much company-wide net income did {c} report for the full fiscal year {y}?",
    "According to the note, what was the company-wide net income of {c} for the full fiscal year {y}?",
]
EXTRA_FILLERS = [
    ("goodwill", 100, 3000), ("accounts receivable", 60, 2500), ("accounts payable", 60, 2500),
    ("total liabilities", 2000, 9000), ("shareholders' equity", 1500, 8000),
    ("research and development expense", 30, 1500), ("depreciation and amortization", 30, 1500),
    ("property, plant and equipment", 800, 7000), ("deferred tax assets", 30, 1200),
    ("intangible assets", 60, 2500),
]


def make_item(idx, rng, used):
    it = g.make_base_item(idx, rng, used)
    cell, block = idx % 8, idx // 8
    it["probe_position"], it["style"] = cell % 4, ("list" if cell < 4 else "prose")
    q = next(i for i, t in enumerate(g.QUESTION_TEMPLATES) if t.format(c=it["company"], y=it["year"]) == it["question"])
    it["question_explicit"] = EXPLICIT_Q[q].format(c=it["company"], y=it["year"])
    # balance the option letter of v (30 per letter); the other three options keep their random order
    v_str = g.money(it["v"])
    rest = [o for o in it["options"] if o != v_str]
    rest.insert((cell + block) % 4, v_str)
    it["options"] = rest
    amounts = [it["v"]] + [int(o.replace("$", "").replace(" million", "").replace(",", ""))
                           for o in rest if o.startswith("$")]
    seen, extra = set(amounts), []
    for q_, a, b in rng.sample(EXTRA_FILLERS, 8):
        while True:
            x = rng.randint(a, b)
            if x not in seen and all(abs(x - t) > 0.25 * t for t in amounts):
                seen.add(x)
                break
        extra.append((q_, g.money(x)))
    it["extra_fillers"] = extra
    return it


def probe(cond, it):
    c, y, v = it["company"], it["year"], g.money(it["v"])
    if cond == "IRR_exp":
        return g.render_fact(c, "interest expense", f"fiscal year {y}", v, it["style"])
    if cond == "scope_near_end":
        period = f"fourth quarter of fiscal year {y}"
        return g.render_fact(c, "net income", period if it["style"] == "list" else "the " + period, v, it["style"])
    if cond in LEX:
        return g.render_fact(c, LEX[cond], f"fiscal year {y}", v, it["style"])
    if cond.endswith("_syn"):
        s, q, p = g.probe_label(cond[:-4], it)
        return g.render_fact(s, q.replace("net income", "net earnings"), p, v, it["style"])
    s, q, p = g.probe_label(cond, it)
    return g.render_fact(s, q, p, f"{it['v']:,} million" if cond == "IRR" else v, it["style"])


def build(it, set_name):
    rows, c, y = [], it["company"], it["year"]
    v_str = g.money(it["v"])
    letter = {o: g.LETTERS[i] for i, o in enumerate(it["options"])}
    fillers = it["fillers"] + (it["extra_fillers"] if set_name == "long" else [])
    slot = LONG_POSITIONS[it["probe_position"]] if set_name == "long" else it["probe_position"]
    info = {k: (a, l) for k, a, l in CONDITIONS}
    for cond in COND_SETS[set_name]:
        facts = [g.render_fact(c, q, f"fiscal year {y}", val, it["style"]) for q, val in fillers]
        pr = probe(cond, it)
        facts.insert(slot, pr)
        rows.append({
            "set": set_name, "item_id": it["item_id"], "condition": cond, "axis": info[cond][0], "level": info[cond][1],
            "note": f"Financial note on {c}:\n" + ("\n" if it["style"] == "list" else " ").join(facts),
            "probe": pr, "n_facts": len(facts),
            "question": it["question_explicit"] if set_name == "explicit" else it["question"],
            "options": it["options"], "gold": letter[v_str if cond in ANSWERABLE else g.UNK_TEXT],
            "v": it["v"], "v_letter": letter[v_str], "unk_letter": letter[g.UNK_TEXT],
            "probe_position": it["probe_position"], "style": it["style"],
            "company": c, "year": y, "subsidiary": it["subsidiary"], "other_company": it["other_company"],
            "segment": it["segment"],
        })
    return rows


def check(rows, n_items):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["item_id"]].append(r)
        key = (r["set"], r["item_id"], r["condition"])
        for i, opt in enumerate(r["options"]):
            if g.LETTERS[i] == r["unk_letter"]:
                continue
            n = g.count_amount(r["note"], opt.replace("$", "").replace(" million", ""))
            assert n == (1 if g.LETTERS[i] == r["v_letter"] else 0), (key, "option value count")   # (i), (ii)
        if r["condition"] != "IRR":
            assert r["options"][g.LETTERS.index(r["v_letter"])] in r["note"], (key, "surface form")  # (iii)
        assert r["gold"] == (r["v_letter"] if r["condition"] in ANSWERABLE else r["unk_letter"]), key
        assert r["n_facts"] == (12 if r["set"] == "long" else 4), key
    for iid, rs in by.items():                                                                        # (iv), (v)
        for k in ("probe_position", "style", "n_facts", "question"):
            assert len({r[k] for r in rs}) == 1, (iid, k)
        assert len({tuple(r["options"]) for r in rs}) == 1, iid
        ans = next(r for r in rs if r["condition"] == "ANS")
        for r in rs:
            assert r["note"].replace(r["probe"], "@") == ans["note"].replace(ans["probe"], "@"), (iid, "differs outside the probe")
            if r["condition"] != "ANS":
                assert ans["probe"].lstrip("- ").rstrip(".") not in r["note"], (iid, r["condition"], "target embedded")
    one = [rs[0] for rs in by.values()]                                                               # (vi) crossing
    cells = collections.Counter((r["probe_position"], r["style"]) for r in one)
    letters = collections.Counter(r["v_letter"] for r in one)
    assert len(cells) == 8 and set(cells.values()) == {n_items // 8}, cells
    assert len(letters) == 4 and set(letters.values()) == {n_items // 4}, letters


def main():
    cfg = yaml.safe_load(open("config3.yaml"))
    os.makedirs("data3", exist_ok=True)
    for seed, n, sets in ((cfg["seed"], cfg["n_items"], {"short": "short", "long": "long", "explicit": "explicit"}),
                          (cfg["pilot_seed"], cfg["n_pilot_items"], {"pilot": "short", "pilot_long": "long"})):
        rng, used = random.Random(seed), set()
        items = [make_item(i, rng, used) for i in range(n)]
        for fname, set_name in sets.items():
            rows = [r for it in items for r in build(it, set_name)]
            check(rows, n)
            with open(f"data3/{fname}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            print(f"data3/{fname}.jsonl: {len(rows)} rows ({n} items x {len(COND_SETS[set_name])} conditions)")


if __name__ == "__main__":
    main()
