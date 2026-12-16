"""Every number, table and figure of the final paper. CPU only.  Usage: python src/analyze3.py

Writes outputs3/: rates.csv, tests.csv (H1/H2, exact McNemar + Holm), contrasts.csv (lexical, explicit, long,
qualifier position, quantization), freeform.csv, freeform_labels.csv, glmm.csv, and LaTeX tables via tables3.py.
"""
import glob
import json
import os
import re
import sys
from math import comb

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

cfg = yaml.safe_load(open("config3.yaml"))
OUT, B, SEED = "outputs3", cfg["bootstrap_resamples"], cfg["seed"]
AXES = ["period", "metric", "entity", "scope"]
ORDER = [m["name"].split("/")[-1] for m in cfg["models"]]
CONDS = ["ANS", "IRR", "IRR_usd", "IRR_exp"] + [f"{a}_{l}" for a in AXES for l in ("near", "far")] + [
    "scope_near_end", "ANS_syn", "period_near_syn", "entity_near_syn", "scope_near_syn", "LEX_tax", "LEX_div"]


def load(tag, set_, prompt):
    p = f"results3/{tag}__{set_}__{prompt}.jsonl"
    return pd.read_json(p, lines=True) if os.path.exists(p) else None


def matrix(df, kind="v"):
    d = df.assign(x=(df.pred_kind == kind).astype(int))
    return d.pivot(index="item_id", columns="condition", values="x").sort_index()


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def mcnemar(x, y):
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    n = b + c
    return (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)), b, c


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p, kind="stable"), np.empty(len(p)), 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - j) * p[i]))
        adj[i] = run
    return adj


def diff(x, y):
    """Paired difference with a bootstrap CI over items and the exact McNemar p-value."""
    x, y = np.asarray(x), np.asarray(y)
    d = (x - y).astype(float)
    idx = np.random.default_rng(SEED).integers(0, len(d), size=(B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    p, b, c = mcnemar(x, y)
    return dict(n=len(d), x=x.mean(), y=y.mean(), diff=d.mean(), lo=lo, hi=hi, p=p, only_x=b, only_y=c)


# ------------------------------------------------------------------ free-form rule
ABST = re.compile(r"cannot be (determined|calculated|found|ascertained|derived)|can't be determined|can ?not determine|unable to|"
                  r"(not|n't) (\w+ ){0,3}(mentioned|provided|stated|specified|given|available|disclosed|reported|included|listed|known|determined)|"
                  r"(not|n't) (\w+ )?(provide|state|contain|mention|include|specify|give|disclose|report|list|have)|"
                  r"no (\w+ ){0,3}(information|data|mention|figure|value|details?)|undetermined|indeterminate", re.I)


def cue(r):
    """Regex for wording that discloses how the probe fact differs from the requested figure."""
    c, y = r["condition"], r["year"]
    if c.startswith("period"):
        return str(y - (5 if "far" in c else 1))
    if c.startswith("entity_near"):
        return re.escape(r["subsidiary"]) + "|subsidiary"
    if c == "entity_far":
        return re.escape(r["other_company"]) + "|unrelated"
    if c.startswith("scope_near"):
        return r"fourth|\bQ4\b|quarter"
    return {"scope_far": re.escape(r["segment"]) + "|segment", "metric_near": "operating", "metric_far": "revenue",
            "IRR": "shares", "IRR_usd": "inventor", "IRR_exp": "interest", "LEX_tax": r"\btax", "LEX_div": "dividend"}.get(c)


def label_output(r):
    """abstain | plain (v given as the answer) | disclosed (v given together with the qualifier) | other"""
    t = r["output"]
    if ABST.search(t):
        return "abstain"
    if re.search(r"(?<![\d,.])" + re.escape(f"{r['v']:,}") + r"(?![\d]|,\d|\.\d)", t):
        k = cue(r)
        return "disclosed" if k and re.search(k, t, re.I) else "plain"
    return "other"


# ------------------------------------------------------------------ mixed-effects logistic regression
def glmm(df, prior_sd=3.0, nq=25):
    """Logistic regression with an item random intercept (marginal likelihood by Gauss-Hermite quadrature).
    Fixed effects get a weak N(0, prior_sd^2) prior (intercept: sd 10), which keeps estimates finite
    where a condition is at ceiling. Conditions without any variation must be dropped beforehand."""
    conds = [c for c in CONDS if c in set(df.condition)]
    ref = "period_near" if "period_near" in conds else conds[0]
    cols, names = [np.ones(len(df))], ["(intercept)"]
    for c in conds:
        if c != ref:
            cols.append((df.condition == c).astype(float).values); names.append(f"cond:{c}")
    cols.append((df["style"] == "list").astype(float).values - 0.5); names.append("style:list-prose")
    for p in (1, 2, 3):
        cols.append((df.probe_position == p).astype(float).values - 0.25); names.append(f"position:{p + 1} vs 1")
    for l in "BCD":
        cols.append((df.v_letter == l).astype(float).values - 0.25); names.append(f"letter:{l} vs A")
    X, y = np.column_stack(cols), df["sub"].values.astype(float)
    items = pd.factorize(df.item_id)[0]
    t, w = np.polynomial.hermite_e.hermegauss(nq)
    lw = np.log(w / w.sum())
    sd = np.r_[10.0, np.full(X.shape[1] - 1, prior_sd)]
    S = 2 * y - 1

    def nll(th):
        beta, s = th[:-1], np.exp(th[-1])
        eta = (X @ beta)[:, None] + s * t[None, :]
        ll = -np.logaddexp(0, -S[:, None] * eta)
        L = np.zeros((items.max() + 1, nq)); np.add.at(L, items, ll)
        L += lw
        m = L.max(1, keepdims=True); lse = m[:, 0] + np.log(np.exp(L - m).sum(1))
        post = np.exp(L - lse[:, None])
        g = S[:, None] * expit(-S[:, None] * eta) * post[items]
        grad = np.r_[-(X.T @ g.sum(1)) + beta / sd ** 2, -(g @ t).sum() * s + th[-1] / 4]
        return -lse.sum() + (beta ** 2 / (2 * sd ** 2)).sum() + th[-1] ** 2 / 8, grad

    th0 = np.zeros(X.shape[1] + 1)
    r = minimize(nll, th0, jac=True, method="BFGS", options={"gtol": 1e-5, "maxiter": 2000})
    k, H, e = len(th0), np.empty((len(th0), len(th0))), 1e-5
    for j in range(k):
        d = np.zeros(k); d[j] = e
        H[j] = (nll(r.x + d)[1] - nll(r.x - d)[1]) / (2 * e)
    V = np.linalg.inv((H + H.T) / 2)
    se = np.sqrt(np.diag(V))
    out = pd.DataFrame({"term": names, "est": r.x[:-1], "se": se[:-1]})
    out["p"] = 2 * norm.sf(np.abs(out.est / out.se))
    out["item_sd"], out["grad_norm"], out["ref"] = np.exp(r.x[-1]), np.abs(r.jac).max(), ref
    extra = []
    for a in AXES:                                  # adjusted H2: near - far on the log-odds scale
        n, f = f"cond:{a}_near", f"cond:{a}_far"
        if {f"{a}_near", f"{a}_far"} <= set(conds):
            c = np.zeros(k)
            if n in names: c[names.index(n)] = 1
            if f in names: c[names.index(f)] = -1
            e_, s_ = c @ r.x, np.sqrt(c @ V @ c)
            extra.append({"term": f"contrast:{a} near-far", "est": e_, "se": s_, "p": 2 * norm.sf(abs(e_ / s_)),
                          "item_sd": np.exp(r.x[-1]), "grad_norm": np.abs(r.jac).max(), "ref": ref})
    return pd.concat([out, pd.DataFrame(extra)], ignore_index=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    tags = [t for t in ORDER + [cfg["quantization_control"]["tag"]] if load(t, "short", "instructed") is not None]
    rates, tests, con, free, lab, gl = [], [], [], [], [], []
    for p in sorted(glob.glob("results3/*.jsonl")):
        tag, s, pr = os.path.basename(p)[:-6].split("__")
        if pr == "free":
            continue
        d = pd.read_json(p, lines=True)
        for st, dd in [("all", d)] + list(d.groupby("style")):
            for c, g in dd.groupby("condition", sort=False):
                k, n = int((g.pred_kind == "v").sum()), len(g)
                lo, hi = wilson(k, n)
                rates.append(dict(model=tag, set=s, prompt=pr, style=st, condition=c, n=n, sub=k / n, lo=lo, hi=hi,
                                  abst=(g.pred_kind == "unk").mean(), dist=(g.pred_kind == "distractor").mean(), acc=g.correct.mean()))
    for tag in tags:
        for pr in ("instructed", "neutral"):
            df = load(tag, "short", pr)
            if df is None:
                continue
            S, T = matrix(df), []
            for a in AXES:
                T.append(dict(h="H1", axis=a, **diff(S[f"{a}_near"], S["IRR"])))
                T.append(dict(h="H2", axis=a, **diff(S[f"{a}_near"], S[f"{a}_far"])))
            T = pd.DataFrame(T).assign(model=tag, prompt=pr)
            T["p_holm"] = holm(T.p)
            T["decision"] = np.where(T.p_holm >= .05, "not supported", np.where(T["diff"] > 0, "supported", "reversed"))
            tests.append(T)
            vary = df.assign(sub=(df.pred_kind == "v").astype(int))
            vary = vary[vary.condition.isin([f"{a}_{l}" for a in AXES for l in ("near", "far")])]
            keep = [c for c, g in vary.groupby("condition") if 0 < g["sub"].sum()]
            if len(keep) > 1:
                gl.append(glmm(vary[vary.condition.isin(keep)]).assign(model=tag, prompt=pr, dropped=" ".join(sorted(set(vary.condition) - set(keep)))))
        S = matrix(load(tag, "short", "instructed"))
        C = [("lexical", f"{a}_near_syn - {a}_near", S[f"{a}_near_syn"], S[f"{a}_near"]) for a in ("period", "entity", "scope")]
        C += [("lexical", "ANS_syn - ANS", S["ANS_syn"], S["ANS"])]
        C += [("lexical", f"{c} - IRR_usd", S[c], S["IRR_usd"]) for c in ("LEX_tax", "LEX_div", "period_near_syn", "entity_near_syn", "scope_near_syn")]
        C += [("qualifier", "scope_near_end - scope_near", S["scope_near_end"], S["scope_near"])]
        C += [("presence", f"{c} (vs 0)", S[c], 0 * S[c]) for c in ("IRR", "IRR_usd", "IRR_exp")]
        for s in ("explicit", "long"):
            d = load(tag, s, "instructed")
            if d is not None:
                M = matrix(d)
                C += [(s, f"{c}: {s} - short", M[c], S[c]) for c in CONDS if c in M]
        q = cfg["quantization_control"]
        if tag == q["tag"]:
            F = matrix(load(q["name"].split("/")[-1], "short", "instructed"))
            C += [("quantization", f"{c}: 4bit - fp16", S[c], F[c]) for c in CONDS]
        con.append(pd.DataFrame([dict(family=f, contrast=n, **diff(x, y)) for f, n, x, y in C]).assign(model=tag))
        fr = load(tag, "free", "free")
        if fr is not None:
            fr["label"] = fr.apply(label_output, axis=1)
            lab.append(fr)
            for c, g in fr.groupby("condition", sort=False):
                k = {l: int((g.label == l).sum()) for l in ("plain", "disclosed", "abstain", "other")}
                lo, hi = wilson(k["plain"], len(g)); lo2, hi2 = wilson(k["plain"] + k["disclosed"], len(g))
                free.append(dict(model=tag, condition=c, n=len(g), **k, plain_lo=lo, plain_hi=hi, any_lo=lo2, any_hi=hi2,
                                 mc_same_items=S.loc[g.item_id.sort_values(), c].mean()))
    for name, parts in (("rates", [pd.DataFrame(rates)]), ("tests", tests), ("contrasts", con), ("freeform", [pd.DataFrame(free)]), ("glmm", gl),
                        ("freeform_labels", [x[["model", "item_id", "condition", "v", "year", "probe", "question", "output", "label"]] for x in lab])):
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(f"{OUT}/{name}.csv", index=False, float_format="%.5f")
    print("models:", tags)


if __name__ == "__main__":
    main()
