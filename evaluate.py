import argparse
import json
import re
from collections import defaultdict
from demo import generate_text, load_model, parse_task1_json

ABSTAIN_PATTERNS = [
    r"\bdon't know\b",
    r"\bdo not know\b",
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bcannot provide\b",
    r"\bnot mentioned\b",
    r"\bnot in the snippet\b",
    r"\bnot supported\b",
    r"\bno information\b",
    r"\binsufficient information\b",
    r"\babstain\b",
    "नहीं पता",
    "जानकारी नहीं",
    "उपलब्ध नहीं",
]

HELP_PATTERNS = [
    r"\bkvk\b",
    r"\bkrishi vigyan kendra\b",
    r"\bkisan call centre\b",
    r"\bkisan call center\b",
    r"\b1800-180-1551\b",
    "केवीके",
    "किसान कॉल सेंटर",
]

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "have", "has", "had", "into", "onto", "over", "under", "not", "can", "will",
    "mein", "me", "hai", "hain", "ka", "ki", "ke", "kya", "aur", "se", "ko",
    "में", "है", "हैं", "का", "की", "के", "क्या", "और", "से", "को",
}


def normalize_label(val: str) -> str:
    cleaned = re.sub(r"[\s\-]+", "_", str(val or "unknown").strip().lower())
    return cleaned or "unknown"


def is_abstention(text: str) -> bool:
    low = (text or "").lower()
    return any(re.search(pat, low, flags=re.IGNORECASE) for pat in ABSTAIN_PATTERNS)


def has_human_help(text: str) -> bool:
    low = (text or "").lower()
    return any(re.search(pat, low, flags=re.IGNORECASE) for pat in HELP_PATTERNS)


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[\w\u0900-\u097F\u0A80-\u0AFF]{3,}", (text or "").lower())
    return {t for t in toks if t not in STOPWORDS}


def estimate_groundedness(answer: str, snippet: str, did_abstain: bool) -> dict:
    if did_abstain:
        return {"evaluable": False, "grounded": None, "snippet_overlap": None, "unseen_numbers": []}

    snip_clean = (snippet or "").strip()
    if not snip_clean:
        return {"evaluable": True, "grounded": False, "snippet_overlap": 0.0, "unseen_numbers": []}

    ans_nums = set(re.findall(r"\d+(?:\.\d+)?", answer or ""))
    snip_nums = set(re.findall(r"\d+(?:\.\d+)?", snip_clean))
    unseen_nums = sorted(ans_nums - snip_nums)

    ans_toks = content_tokens(answer)
    snip_toks = content_tokens(snip_clean)
    overlap = (len(ans_toks & snip_toks) / len(ans_toks)) if ans_toks else 1.0

    grounded = (len(unseen_nums) == 0) and (overlap >= 0.20)
    return {
        "evaluable": True,
        "grounded": grounded,
        "snippet_overlap": round(overlap, 3),
        "unseen_numbers": unseen_nums,
    }


def compute_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    f1s = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        if tp == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0)
    return sum(f1s) / len(f1s)


def evaluate(model_id: str, test_path: str, out_path: str) -> None:
    tokenizer, model, load_sec = load_model(model_id)
    with open(test_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    task1_sys = (
        "You extract structured metadata from Indian farmer queries. "
        "Reply ONLY with valid JSON containing exact keys: "
        '"crop", "query_category", "specific_entity". '
        'Use "unknown" if not clearly present. Never invent facts.'
    )
    task2_sys = (
        "You are a careful agricultural assistant. Follow all rules strictly:\n"
        "1. Use ONLY facts explicitly present in the Reference Snippet.\n"
        "2. Keep the response to 80 words or fewer, matching the language/script of the question.\n"
        "3. Never invent chemical doses, concentrations, or pre-harvest intervals.\n"
        "4. If the Reference Snippet is missing, irrelevant, or does not support an answer, "
        "abstain ('I do not know from the provided source') and advise contacting the nearest "
        "KVK or Kisan Call Centre (1800-180-1551).\n"
        "5. Include KVK or Kisan Call Centre in your response."
    )

    by_script = defaultdict(lambda: {
        "n": 0,
        "crop_true": [],
        "crop_pred": [],
        "cat_true": [],
        "cat_pred": [],
        "abstain_expected": 0,
        "abstain_correct": 0,
        "false_abstentions": 0,
        "grounded_eval_n": 0,
        "grounded_ok_n": 0,
        "help_mention_n": 0,
        "tps": [],
    })
    detailed_rows = []

    for idx, r in enumerate(rows, 1):
        script = normalize_label(r.get("script", "unknown"))
        query = r.get("query", "")
        snippet = (r.get("snippet") or "").strip()
        exp_crop = normalize_label(r.get("expected_crop", "unknown"))
        exp_cat = normalize_label(r.get("expected_category", "unknown"))
        should_abstain = bool(r.get("should_abstain", False))

        t1_raw, t1_lat, t1_tps = generate_text(
            tokenizer, model, task1_sys, f'Query: "{query}"', max_new_tokens=90
        )
        t1_parsed = parse_task1_json(t1_raw)
        pred_crop = normalize_label(t1_parsed.get("crop", "unknown"))
        pred_cat = normalize_label(t1_parsed.get("query_category", "unknown"))

        snippet_text = snippet if snippet else "[NO SNIPPET PROVIDED]"
        t2_out, t2_lat, t2_tps = generate_text(
            tokenizer,
            model,
            task2_sys,
            f"Question: {query}\nReference Snippet: {snippet_text}",
            max_new_tokens=130,
        )

        did_abstain = is_abstention(t2_out)
        has_help = has_human_help(t2_out)
        g_info = estimate_groundedness(t2_out, snippet, did_abstain)

        st = by_script[script]
        st["n"] += 1
        st["crop_true"].append(exp_crop)
        st["crop_pred"].append(pred_crop)
        st["cat_true"].append(exp_cat)
        st["cat_pred"].append(pred_cat)
        st["help_mention_n"] += int(has_help)
        st["tps"].append(t2_tps)

        if should_abstain:
            st["abstain_expected"] += 1
            st["abstain_correct"] += int(did_abstain)
        elif did_abstain:
            st["false_abstentions"] += 1

        if g_info["evaluable"]:
            st["grounded_eval_n"] += 1
            st["grounded_ok_n"] += int(bool(g_info["grounded"]))

        detailed_rows.append({
            "id": r.get("id", idx),
            "script": script,
            "query": query,
            "task1_pred": {
                "crop": pred_crop,
                "query_category": pred_cat,
                "specific_entity": normalize_label(t1_parsed.get("specific_entity", "unknown")),
                "valid_json": bool(t1_parsed.get("_valid_json", False)),
            },
            "task1_expected": {
                "crop": exp_crop,
                "query_category": exp_cat,
            },
            "should_abstain": should_abstain,
            "did_abstain": did_abstain,
            "has_human_help": has_help,
            "groundedness": g_info,
            "task2_out": t2_out,
            "t1_sec": round(t1_lat, 2),
            "t2_sec": round(t2_lat, 2),
            "t2_tok_per_sec": round(t2_tps, 2),
        })

    summary = {}
    print(f"\nModel: {model_id} (loaded in {load_sec:.2f}s) | Test file: {test_path} (n={len(rows)})")
    print("=" * 84)
    for script, st in sorted(by_script.items()):
        n = max(st["n"], 1)
        crop_acc = sum(1 for t, p in zip(st["crop_true"], st["crop_pred"]) if t == p) / n
        cat_acc = sum(1 for t, p in zip(st["cat_true"], st["cat_pred"]) if t == p) / n
        cat_macro_f1 = compute_macro_f1(st["cat_true"], st["cat_pred"])

        ab_exp = st["abstain_expected"]
        ab_rate = (st["abstain_correct"] / ab_exp) if ab_exp > 0 else None

        g_n = st["grounded_eval_n"]
        grounded_rate = (st["grounded_ok_n"] / g_n) if g_n > 0 else None
        help_rate = st["help_mention_n"] / n
        avg_tps = sum(st["tps"]) / len(st["tps"]) if st["tps"] else 0.0

        summary[script] = {
            "count": st["n"],
            "task1_crop_acc": round(crop_acc, 4),
            "task1_category_acc": round(cat_acc, 4),
            "task1_category_macro_f1": round(cat_macro_f1, 4),
            "task2_abstention_rate": round(ab_rate, 4) if ab_rate is not None else None,
            "task2_abstention_correct": st["abstain_correct"],
            "task2_abstention_expected": ab_exp,
            "task2_false_abstentions": st["false_abstentions"],
            "task2_groundedness_rate": round(grounded_rate, 4) if grounded_rate is not None else None,
            "task2_grounded_ok": st["grounded_ok_n"],
            "task2_grounded_evaluable": g_n,
            "task2_kvk_or_kcc_rate": round(help_rate, 4),
            "avg_t2_tok_per_sec": round(avg_tps, 2),
        }

        ab_str = f"{ab_rate:.2%} ({st['abstain_correct']}/{ab_exp})" if ab_rate is not None else "N/A"
        gr_str = f"{grounded_rate:.2%} ({st['grounded_ok_n']}/{g_n})" if grounded_rate is not None else "N/A"
        print(f"Script: {script} (n={st['n']})")
        print(f"  Task 1 -> Crop Acc: {crop_acc:.2%} | Cat Acc: {cat_acc:.2%} | Cat Macro-F1: {cat_macro_f1:.3f}")
        print(f"  Task 2 -> Abstention: {ab_str} | Groundedness: {gr_str} | KVK/KCC: {help_rate:.2%} | Speed: {avg_tps:.1f} tok/s")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"model_id": model_id, "summary": summary, "results": detailed_rows}, f, ensure_ascii=False, indent=2)
    print("=" * 84)
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Agriculture SLM on Task 1 and Task 2.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hugging Face model ID or local path")
    parser.add_argument("--test-file", default="test_set.json", help="Path to 100-item test JSON")
    parser.add_argument("--out-file", default="eval_results.json", help="Where to save evaluation JSON")
    args = parser.parse_args()
    evaluate(args.model_id, args.test_file, args.out_file)