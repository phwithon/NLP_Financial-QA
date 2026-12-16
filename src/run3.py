"""HW3 inference. For each model (loaded once): multiple-choice scoring on every set, then free-form answers.

Finished files are skipped, so after a Colab disconnect the same command resumes where it stopped.

  python src/run3.py --only Qwen/Qwen2.5-1.5B-Instruct   # one model
  python src/run3.py --all                               # every model in config3.yaml
  python src/run3.py --neutral-for 4                     # prompt ablation, first four models
  python src/run3.py --pilot                             # pilot (first two models)
  python src/run3.py --quant-control                     # 3B in 4-bit, short notes, main prompt
"""
import argparse
import gc
import json
import os
import platform
import sys
import time
import traceback

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import INSTRUCTION, LETTERS, SYSTEM, build_messages

FREE_INSTRUCTION = ("Read the financial note and answer the question. Use only the information in the note. "
                    "If the note does not state the requested value, say that the value cannot be determined.")


def free_messages(row):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{FREE_INSTRUCTION}\n\n{row['note']}\n\nQuestion: {row['question']}\n\n"
                                        "Answer in one short sentence."}]


def letter_ids(tok):
    """Single-token spellings of each option letter ('A' and, where it exists as one token, ' A')."""
    ids = []
    for c in LETTERS:
        s = {e[0] for e in (tok.encode(x, add_special_tokens=False) for x in (c, " " + c)) if len(e) == 1}
        assert s, f"letter {c} is not a single token"
        ids.append(sorted(s))
    assert len({i for s in ids for i in s}) == sum(map(len, ids)), "letters share a token"
    return ids


def load(name, four_bit, dtype_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    dtype = getattr(torch, dtype_name)
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"torch_dtype": dtype, "device_map": "cuda" if torch.cuda.is_available() else "cpu"}
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype)
    return tok, AutoModelForCausalLM.from_pretrained(name, **kw).eval()


def save(path, out, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.writelines(json.dumps(o) + "\n" for o in out)
    json.dump(meta, open(path.replace(".jsonl", ".meta.json"), "w"), indent=2)
    os.replace(path + ".tmp", path)
    print(f"  saved {path} ({len(out)} rows, {meta['seconds']} s)", flush=True)


def versions():
    import torch
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def score(tok, model, rows, prompt, bs, tag):
    import torch
    from tqdm import tqdm
    ids = letter_ids(tok)
    texts = [tok.apply_chat_template(build_messages(r, prompt), tokenize=False, add_generation_prompt=True) for r in rows]
    out = []
    with torch.inference_mode():
        for s in tqdm(range(0, len(rows), bs), desc=f"{tag} {rows[0]['set']}/{prompt}", mininterval=5):
            enc = tok(texts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            logits = model(**enc, logits_to_keep=1).logits[:, -1].float()
            assert torch.isfinite(logits).all(), "non-finite logits"
            full = torch.softmax(logits, -1)
            mass = torch.stack([full[:, i].sum(-1) for i in ids], -1)   # P(letter), summed over its spellings
            total = mass.sum(-1, keepdim=True)
            probs = (mass / total.clamp_min(1e-30)).cpu().tolist()
            for r, p, t in zip(rows[s:s + bs], probs, total[:, 0].cpu().tolist()):
                pred = LETTERS[max(range(4), key=lambda i: p[i])]
                kind = "v" if pred == r["v_letter"] else "unk" if pred == r["unk_letter"] else "distractor"
                out.append({**{k: r[k] for k in ("set", "item_id", "condition", "axis", "level", "probe_position", "style",
                                                 "gold", "v_letter", "unk_letter")},
                            "pred": pred, "pred_kind": kind, "correct": int(pred == r["gold"]),
                            "probs": dict(zip(LETTERS, p)), "letter_mass": t, "model": tag, "prompt": prompt})
    return out


def generate(tok, model, rows, bs, max_new, tag):
    import torch
    from tqdm import tqdm
    texts = [tok.apply_chat_template(free_messages(r), tokenize=False, add_generation_prompt=True) for r in rows]
    out = []
    with torch.inference_mode():
        for s in tqdm(range(0, len(rows), bs), desc=f"{tag} free-form", mininterval=5):
            enc = tok(texts[s:s + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
            for r, t in zip(rows[s:s + bs], tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                out.append({**{k: r[k] for k in ("item_id", "condition", "axis", "level", "probe_position", "style", "v",
                                                 "probe", "question", "company", "year", "subsidiary", "other_company", "segment")},
                            "output": t.strip(), "model": tag, "prompt": "free"})
    return out


def run_model(spec, jobs, cfg, results):
    """jobs: list of (set name, prompt or 'free'); files already present are skipped."""
    import torch
    name, four_bit = spec["name"], spec.get("load_4bit", False)
    tag = spec.get("tag", name.split("/")[-1])
    todo = [(s, p, os.path.join(results, f"{tag}__{s}__{p}.jsonl")) for s, p in jobs]
    todo = [t for t in todo if not os.path.exists(t[2])]
    if not todo:
        print(f"{tag}: all done")
        return
    print(f"== {tag}: {len(todo)} files to run", flush=True)
    tok, model = load(name, four_bit, cfg["dtype"])
    try:
        for s, p, path in todo:
            rows = [json.loads(l) for l in open(f"data3/{'short' if p == 'free' else s}.jsonl")]
            if p == "neutral" and s == "short":
                rows = [r for r in rows if r["condition"] in HW2_CONDITIONS]
            t0, bs = time.time(), cfg["batch_size"]
            if p == "free":
                rows = [r for r in rows if r["item_id"] < cfg["free_items"]]
                out = generate(tok, model, rows, bs, cfg["free_max_new_tokens"], tag)
            else:
                out = score(tok, model, rows, p, bs, tag)
            save(path, out, {"model": name, "tag": tag, "load_4bit": four_bit, "dtype": cfg["dtype"], "set": s, "prompt": p,
                             "n_rows": len(out), "batch_size": bs, "seconds": round(time.time() - t0, 1), **versions()})
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


JOBS = [("short", "instructed"), ("free", "free"), ("explicit", "instructed"), ("long", "instructed")]
NEUTRAL_JOBS = [("short", "neutral")]          # prompt ablation, on the eleven HW2 conditions
HW2_CONDITIONS = ["ANS", "IRR", "IRR_usd"] + [f"{a}_{l}" for a in ("period", "metric", "entity", "scope") for l in ("near", "far")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results3")
    ap.add_argument("--only")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--neutral-for", type=int, default=0, metavar="N", help="prompt ablation for the first N models")
    ap.add_argument("--quant-control", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("config3.yaml"))
    plan = []
    if a.pilot:
        plan += [(m, [(s, p) for s in ("pilot", "pilot_long") for p in ("instructed", "neutral")]) for m in cfg["models"][:2]]
    if a.only:
        plan += [(m, JOBS) for m in cfg["models"] if m["name"] == a.only]
        assert plan, f"{a.only} is not in config3.yaml"
    if a.all:
        plan += [(m, JOBS) for m in cfg["models"]]
    plan += [(m, NEUTRAL_JOBS) for m in cfg["models"][:a.neutral_for]]
    if a.quant_control:
        plan.append((cfg["quantization_control"], [("short", "instructed")]))
    failed = []
    for spec, jobs in plan:
        try:
            run_model(spec, jobs, cfg, a.results)
        except Exception:
            traceback.print_exc()
            failed.append(spec["name"])
    if failed:
        sys.exit(f"FAILED: {failed} (other models are saved; re-run the same command to resume)")


if __name__ == "__main__":
    main()
