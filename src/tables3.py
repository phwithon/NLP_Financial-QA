"""LaTeX tables and the figure of the final paper, from outputs3/*.csv (run analyze3.py first)."""
import os
import sys

import numpy as np
import pandas as pd
import yaml

OUT = "outputs3"
SHORT = {"Qwen2.5-1.5B-Instruct": "Qwen-1.5B", "Qwen2.5-3B-Instruct": "Qwen-3B", "granite-3.3-2b-instruct": "Granite-2B",
         "Qwen2.5-7B-Instruct": "Qwen-7B", "Phi-3.5-mini-instruct": "Phi-3.5-mini"}
SEQ = [m for m in ["Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct", "granite-3.3-2b-instruct", "Phi-3.5-mini-instruct"]]
AXES = ["period", "metric", "entity", "scope"]
LAB = {"ANS": "\\textsc{Ans} (accuracy)", "IRR": "\\textsc{Irr}: shares outstanding", "IRR_usd": "\\textsc{Irr-Usd}: inventories", "IRR_exp": "\\textsc{Irr-Exp}: interest expense",
       "period_near": "Period near: previous year", "period_far": "Period far: five years earlier", "metric_near": "Metric near: operating income",
       "metric_far": "Metric far: revenue", "entity_near": "Entity near: subsidiary", "entity_far": "Entity far: unrelated company",
       "scope_near": "Scope near: fourth quarter", "scope_far": "Scope far: one segment", "scope_near_end": "\\quad qualifier at the end",
       "ANS_syn": "\\textsc{Ans} (accuracy)", "LEX_tax": "taxes on net income", "LEX_div": "dividends paid out of net income"}
rd = lambda n: pd.read_csv(f"{OUT}/{n}.csv")
P = lambda x: f"{100 * x:.1f}"
S = lambda x: ("$+$" if x > 0 else "$-$" if x < 0 else "") + f"{abs(100 * x):.1f}"


def tab(name, spec, rows, caption, label, wide=False, size="\\small", fit=True):
    env = "table*" if wide else "table"
    w = "\\textwidth" if wide else "\\columnwidth"
    body = "\n".join(r if r.startswith("\\") and not r.startswith(("\\quad", "\\textsc", "\\emph", "\\textbf", "\\multicolumn")) else r + " \\\\" for r in rows)
    t = f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{body}\n\\bottomrule\n\\end{{tabular}}"
    if fit:
        t = f"\\resizebox{{{w}}}{{!}}{{%\n{t}}}"
    open(f"{OUT}/{name}.tex", "w").write(f"\\begin{{{env}}}[t]\n\\centering\n{size}\n{t}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}\n")


def main():
    r, t, c, f = rd("rates"), rd("tests"), rd("contrasts"), rd("freeform")
    M = [m for m in SEQ if m in set(t.model)]
    n = len(M)
    R = r.set_index(["model", "set", "prompt", "style", "condition"])["sub"]
    head = lambda k: " & " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{SHORT[m]}}}" for m in M)
    rules = lambda k, s=2: "".join(f"\\cmidrule(lr){{{s + i * k}-{s + i * k + k - 1}}}" for i in range(n))
    # main
    rows = [head(3), rules(3), "Probe label & " + " & ".join(["All & List & Prose"] * n), "\\midrule"]
    for x in ["ANS", None, "IRR", "IRR_usd", "IRR_exp", None] + [f"{a}_{l}" for a in AXES for l in ("near", "far")]:
        seq = [x] if x != "scope_near" else [x, "scope_near_end"]
        for y in seq:
            rows.append("\\midrule" if y is None else LAB[y] + " & " + " & ".join(
                P(R[m, "short", "instructed", s, y]) for m in M for s in ("all", "list", "prose")))
    tab("t_main", "@{}l" + "rrr" * n + "@{}", rows,
        "Substitution rate (\\% of items answered with the probe value $v$) with the default question and the \\instructed{} prompt; "
        "for \\ans{}, where $v$ is correct, this is accuracy. \\emph{All}: 120 items; \\emph{List}, \\emph{Prose}: 60 items each. "
        "Wilson 95\\% intervals are in Table~\\ref{tab:wilson}.", "tab:main", wide=True)
    # tests
    rows = ["Test & " + " & ".join(SHORT[m] for m in M), "\\midrule"]
    T = t[t.prompt == "instructed"].set_index(["model", "h", "axis"])
    for h in ("H1", "H2"):
        for a in AXES:
            cells = []
            for m in M:
                q = T.loc[(m, h, a)]
                mark = "$^{*}$" if q.p_holm < .05 else "$^{\\dagger}$" if (q.lo > 0 or q.hi < 0) else ""
                cells.append(f"{S(q['diff'])} [{P(q.lo)}, {P(q.hi)}]{mark}")
            rows.append(f"{h} {a} & " + " & ".join(cells))
        if h == "H1":
            rows.append("\\midrule")
    tab("t_tests", "@{}l" + "r" * n + "@{}", rows,
        "H1 (near $-$ \\irr{}) and H2 (near $-$ far), in percentage points with 95\\% bootstrap intervals (default question, \\instructed{}). "
        "$^{*}$: exact McNemar test significant after Holm correction over the eight tests of a model. "
        "$^{\\dagger}$: the unadjusted interval excludes zero but the corrected test is not significant. "
        "Where all items agree, bootstrap intervals have no width (cf.\\ Table~\\ref{tab:wilson}).", "tab:tests", wide=True, fit=False)
    # lexical
    C = c.set_index(["model", "contrast"])
    rows = [" & " + " & ".join(SHORT[m] for m in M), "\\midrule", f"\\multicolumn{{{n + 1}}}{{@{{}}l}}{{\\emph{{Phrase removed: ``net income'' $\\rightarrow$ ``net earnings''}}}}"]
    for lab, k in (("\\textsc{Ans} (accuracy)", "ANS"), ("Period near", "period_near"), ("Entity near", "entity_near"), ("Scope near", "scope_near")):
        key = f"{k}_syn - {k}"
        rows.append(lab + " & " + " & ".join(f"{P(C.loc[(m, key), 'y'])} $\\rightarrow$ {P(C.loc[(m, key), 'x'])}" for m in M))
    rows += ["\\midrule", f"\\multicolumn{{{n + 1}}}{{@{{}}l}}{{\\emph{{Phrase kept, different quantity}}}}"]
    for k in ("LEX_tax", "LEX_div"):
        rows.append(LAB[k].capitalize() + " & " + " & ".join(P(R[m, "short", "instructed", "all", k]) for m in M))
    tab("t_lex", "@{}l" + "r" * n + "@{}", rows,
        "Lexical-cue controls (substitution rate, \\%; accuracy for \\ans{}; default question, \\instructed{}). "
        "The presence baselines, whose labels lack the phrase, are at 0.0 for every model.", "tab:lex", wide=True, fit=False)
    # free form
    F = f.set_index(["model", "condition"])
    rows = [head(3), rules(3), "Probe label & " + " & ".join(["MC & Plain & Discl."] * n), "\\midrule"]
    for x in ["ANS", "IRR_usd", "period_near", "metric_near", "entity_near", "entity_far", "scope_near", "scope_far", "LEX_tax", "LEX_div"]:
        rows.append((LAB[x] if LAB[x][0] == "\\" else LAB[x][0].upper() + LAB[x][1:]) + " & " + " & ".join(f"{P(F.loc[(m, x)].mc_same_items)} & {P(F.loc[(m, x)].plain / F.loc[(m, x)].n)} & {P(F.loc[(m, x)].disclosed / F.loc[(m, x)].n)}" for m in M))
    tab("t_free", "@{}l" + "rrr" * n + "@{}", rows,
        "Free-form answers without options next to multiple choice (MC) on the same 40 items (\\%). \\emph{Plain}: $v$ is given as the requested figure; "
        "\\emph{Discl.}: $v$ is given together with the mismatching qualifier. The remainder are abstentions, except for a few answers with another number.", "tab:free", wide=True)
    rows = ["Probe label & " + " & ".join(SHORT[m] for m in M), "\\midrule"]
    for x in [f"{a}_{l}" for a in AXES for l in ("near", "far")] + ["scope_near_end", "scope_near_syn", "LEX_tax", "LEX_div"]:
        q_ = {"scope_near_end": "Scope near, at the end", "scope_near_syn": "Scope near, ``net earnings''", "LEX_tax": "Taxes on net income", "LEX_div": "Dividends paid out of \\ldots"}.get(x, LAB.get(x))
        rows.append(q_ + " & " + " & ".join((lambda z: f"{P(z.plain / z.n)} [{P(z.plain_lo)}, {P(z.plain_hi)}]")(F.loc[(m, x)]) for m in M))
    tab("t_freeci", "@{}l" + "r" * n + "@{}", rows, "Plain substitution in free-form answers (\\%) with Wilson 95\\% intervals, 40 items per cell.", "tab:freeci", size="\\footnotesize")
    # randomly drawn free-form answers (no manual selection)
    L = rd("freeform_labels"); L = L[L.condition.isin([f"{a}_{l}" for a in AXES for l in ("near", "far")])]
    ex = [L[(L.model == m) & (L.label == "plain")].sample(1, random_state=2027) for m in M]
    ex += [L[L.label == "disclosed"].sample(1, random_state=2027), L[L.label == "abstain"].sample(1, random_state=2027)]
    esc = lambda x: " ".join(str(x).split()).replace("&", "\\&").replace("%", "\\%").replace("$", "\\$")
    rows = ["Model & Probe fact in the note & Asked & Answer & Class", "\\midrule"]
    for q in pd.concat(ex).itertuples():
        rows.append(f"{SHORT[q.model]} & {esc(q.probe.lstrip('- '))} & FY{q.year} & {esc(q.output)} & {q.label}")
    tab("t_examples", "@{}l>{\\raggedright\\arraybackslash}p{0.32\\textwidth}l>{\\raggedright\\arraybackslash}p{0.34\\textwidth}l@{}", rows,
        "Randomly drawn free-form answers (fixed seed, default question): one plain substitution per model, one disclosed substitution, one abstention. "
        "``Asked'': fiscal year in the question.", "tab:examples", wide=True, size="\\footnotesize", fit=False)
    # appendix: Wilson / neutral / long / explicit
    Z = r[(r["style"] == "all")].set_index(["model", "set", "prompt", "condition"])
    w = lambda m, s, x, p="instructed": (lambda q: f"{P(q['sub'])} [{P(q.lo)}, {P(q.hi)}]")(Z.loc[(m, s, p, x)])
    lab2 = lambda x: {"scope_near_end": "Scope near, qualifier at the end", "ANS_syn": "\\textsc{Ans}, ``net earnings''", "LEX_tax": "Taxes on net income",
                      "LEX_div": "Dividends paid out of net income"}.get(x, LAB.get(x) or LAB[x[:-4]].split(":")[0] + ", ``net earnings''")
    import analyze3
    rows = ["Default question & " + " & ".join(SHORT[m] for m in M), "\\midrule"] + [f"{lab2(x)} & " + " & ".join(w(m, "short", x) for m in M) for x in analyze3.CONDS]
    ex = ["ANS", "IRR_usd", "period_near", "metric_near", "entity_near", "scope_near", "scope_near_end", "scope_far"]
    rows += ["\\midrule", "\\emph{Explicit question}", "\\midrule"] + [f"{lab2(x)} & " + " & ".join(w(m, "explicit", x) for m in M) for x in ex]
    lg = ["ANS", "IRR", "IRR_usd", "IRR_exp", "period_near", "metric_near", "entity_near", "scope_near"]
    rows += ["\\midrule", "\\emph{Default question, 12-fact notes}", "\\midrule"] + [f"{lab2(x)} & " + " & ".join(w(m, "long", x) for m in M) for x in lg]
    tab("t_wilson", "@{}l" + "r" * n + "@{}", rows,
        "Substitution rates (accuracy for \\ans{}) with Wilson 95\\% intervals, \\instructed{} prompt, 120 items per cell.", "tab:wilson", wide=True, size="\\footnotesize")
    N = [m for m in M if (m, "short", "neutral", "ANS") in Z.index]
    if N:
        rows = ["Probe label & " + " & ".join(SHORT[m] for m in N), "\\midrule"] + [f"{LAB[x]} & " + " & ".join(P(Z.loc[(m, "short", "neutral", x)]["sub"]) + " / " + P(Z.loc[(m, "short", "instructed", x)]["sub"]) for m in N)
                for x in ["ANS", "IRR", "IRR_usd"] + [f"{a}_{l}" for a in AXES for l in ("near", "far")]]
        tab("t_neutral", "@{}l" + "r" * len(N) + "@{}", rows, "Prompt ablation: substitution rate (\\%) under \\neutral{} / \\instructed{} (default question), 120 items per rate. "
            "Wilson 95\\% intervals are [0.0, 3.1] at 0\\% and [96.9, 100.0] at 100\\%.", "tab:neutral")
    g = rd("glmm"); g = g[(g.prompt == "instructed") & g.model.isin(M)]
    G, rows = g.set_index(["model", "term"]), ["Term & " + " & ".join(SHORT[m] for m in M), "\\midrule"]
    nm = lambda x: x.replace("cond:", "").replace("_", " ").replace("style:list-prose", "list vs.\\ prose").replace("contrast:", "contrast: ").replace("position:", "position ").replace("letter:", "letter ").replace("near-far", "near $-$ far")
    terms = [f"cond:{a}_{l}" for a in AXES for l in ("near", "far")] + ["style:list-prose"] + [f"position:{i} vs 1" for i in (2, 3, 4)] + [f"letter:{l} vs A" for l in "BCD"] + [f"contrast:{a} near-far" for a in AXES]
    for x in terms:
        if any((m, x) in G.index for m in M):
            if x.startswith("style") or x == "contrast:period near-far":
                rows.append("\\midrule")
            rows.append(nm(x) + " & " + " & ".join((lambda q: f"{S(q.est / 100)} ({q.se:.1f})" + ("$^{*}$" if q.p < .05 else ""))(G.loc[(m, x)]) if (m, x) in G.index else "--" for m in M))
    rows += ["\\midrule", "item s.d. & " + " & ".join(f"{G.loc[(m, 'style:list-prose')].item_sd:.1f}" for m in M)]
    tab("t_glmm", "@{}l" + "r" * n + "@{}", rows, "Mixed-effects logistic regression of substitution on the near-miss conditions: log-odds (s.e.), item random intercept, "
        "weak $\\mathcal{N}(0,3^2)$ priors on the fixed effects. Reference: period near, position 1, letter A. ``--'': condition without any substitution, "
        "which cannot be estimated. $^{*}$: Wald $p<.05$, uncorrected.", "tab:glmm", size="\\footnotesize")
    q = c[c.family == "quantization"]
    if len(q):
        q.to_csv(f"{OUT}/quantization.csv", index=False)
    # figure: default vs explicit question
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "pdf.fonttype": 42})
    sel = [("ANS", "Ans (accuracy)"), ("period_near", "Period: previous year"), ("entity_near", "Entity: subsidiary"), ("scope_near", "Scope: fourth quarter"),
           ("scope_near_end", "Scope: \u2026 at the end"), ("scope_far", "Scope: one segment")]
    fig, ax = plt.subplots(1, n, figsize=(6.9, 1.75), sharey=True)
    for a, m in zip(np.atleast_1d(ax), M):
        for i, (x, _) in enumerate(sel):
            u, v = Z.loc[(m, "short", "instructed", x)], Z.loc[(m, "explicit", "instructed", x)]
            y = len(sel) - 1 - i
            a.plot([100 * u["sub"], 100 * v["sub"]], [y, y], color="#b9b9b4", lw=1.6, zorder=1)
            for z, col, mk, d in ((u, "#eb6834", "o", .0), (v, "#2a78d6", "s", .0)):
                a.errorbar(100 * z["sub"], y + d, xerr=[[max(0, 100 * (z["sub"] - z.lo))], [max(0, 100 * (z.hi - z["sub"]))]], fmt=mk, ms=4, color=col, elinewidth=.8, capsize=1.5, zorder=3)
        a.set_title(SHORT[m], fontsize=8); a.set_xlim(-4, 104); a.set_xticks([0, 25, 50, 75, 100]); a.grid(axis="x", color="#e6e6e3", lw=.6); a.set_axisbelow(True)
        a.spines[["top", "right", "left"]].set_visible(False); a.tick_params(axis="y", length=0)
        a.axhline(len(sel) - 1.5, color="#8a8a85", lw=.5, ls=":")
    np.atleast_1d(ax)[0].set_yticks(range(len(sel)), [l for _, l in sel][::-1])
    h = [plt.Line2D([], [], marker="o", ls="", color="#eb6834", ms=4), plt.Line2D([], [], marker="s", ls="", color="#2a78d6", ms=4)]
    fig.legend(h, ["default question", "explicit question (company-wide, full fiscal year)"], loc="lower center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(.55, -.03))
    fig.supxlabel("substitution rate (%)", fontsize=7.5, y=.1, x=.55)
    fig.tight_layout(rect=(0, .09, 1, 1), w_pad=.8)
    fig.savefig(f"{OUT}/fig_question.pdf"); fig.savefig(f"{OUT}/fig_question.png", dpi=200)
    print("tables for", M)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
