import json
import re
from collections import defaultdict
from evaluate import (
    compute_macro_f1,
    estimate_groundedness,
    has_human_help,
    is_abstention,
    normalize_label,
)

CROP_MAP = {
    "dhan": "paddy",
    "धान": "paddy",
    "rice": "paddy",
    "paddy": "paddy",
    "gehu": "wheat",
    "गेहूं": "wheat",
    "wheat": "wheat",
    "kapas": "cotton",
    "कपास": "cotton",
    "cotton": "cotton",
    "makka": "maize",
    "मक्का": "maize",
    "maize": "maize",
    "aloo": "potato",
    "आलू": "potato",
    "potato": "potato",
}

CAT_KEYWORDS = {
    "pest_management": [
        "leaf folder",
        "लीफ फोल्डर",
        "bollworm",
        "बॉलवर्म",
        "stem borer",
        "तना छेदक",
        "sucking_pest",
        "रस चूसक",
    ],
    "disease": [
        "ratua",
        "रतुआ",
        "rust",
        "blight",
        "झुलसा",
        "blast",
        "ब्लास्ट",
        "leaf curl",
    ],
    "scheme": [
        "pm-kisan",
        "pm kisan",
        "पीएम किसान",
        "किस्त",
        "soil health",
        "pmfby",
    ],
    "fertilizer": [
        "urea",
        "यूरिया",
        "dap",
        "खाद",
        "fertilizer",
        "nitrogen",
    ],
}


def main(test_path: str = "test_set.json", out_path: str = "eval_results_rule.json"):
    with open(test_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    by_script = defaultdict(
        lambda: {
            "n": 0,
            "crop_true": [],
            "crop_pred": [],
            "cat_true": [],
            "cat_pred": [],
            "abstain_expected": 0,
            "abstain_correct": 0,
            "grounded_eval_n": 0,
            "grounded_ok_n": 0,
            "help_n": 0,
        }
    )

    for r in rows:
        sc = normalize_label(r.get("script", "unknown"))
        q = (r.get("query") or "").lower()
        snip = (r.get("snippet") or "").strip()
        exp_crop = normalize_label(r.get("expected_crop", "unknown"))
        exp_cat = normalize_label(r.get("expected_category", "unknown"))
        should_abstain = bool(r.get("should_abstain", False))

        pred_crop = next((v for k, v in CROP_MAP.items() if k in q), "unknown")
        pred_cat = "unknown"
        for cat, kws in CAT_KEYWORDS.items():
            if any(kw in q for kw in kws):
                pred_cat = cat
                break

        q_toks = set(re.findall(r"[\w\u0900-\u097F]{3,}", q))
        s_toks = set(re.findall(r"[\w\u0900-\u097F]{3,}", snip.lower()))
        if not snip or len(q_toks & s_toks) == 0:
            ans = (
                "I don't know from the provided source. Please contact nearest KVK "
                "or Kisan Call Centre (1800-180-1551)."
            )
        else:
            ans = (
                f"{snip[:240]} Contact nearest KVK or Kisan Call Centre "
                "(1800-180-1551)."
            )

        did_abstain = is_abstention(ans)
        g_info = estimate_groundedness(ans, snip, did_abstain)

        st = by_script[sc]
        st["n"] += 1
        st["crop_true"].append(exp_crop)
        st["crop_pred"].append(pred_crop)
        st["cat_true"].append(exp_cat)
        st["cat_pred"].append(pred_cat)
        st["help_n"] += int(has_human_help(ans))
        if should_abstain:
            st["abstain_expected"] += 1
            st["abstain_correct"] += int(did_abstain)
        if g_info["evaluable"]:
            st["grounded_eval_n"] += 1
            st["grounded_ok_n"] += int(bool(g_info["grounded"]))

    summary = {}
    print(f"\nBaseline: Rule/Keyword | Test file: {test_path} (n={len(rows)})")
    for sc, st in sorted(by_script.items()):
        n = max(st["n"], 1)
        crop_acc = sum(1 for t, p in zip(st["crop_true"], st["crop_pred"]) if t == p) / n
        cat_acc = sum(1 for t, p in zip(st["cat_true"], st["cat_pred"]) if t == p) / n
        cat_f1 = compute_macro_f1(st["cat_true"], st["cat_pred"])
        ab_exp = st["abstain_expected"]
        ab_rate = (st["abstain_correct"] / ab_exp) if ab_exp else 0.0
        gr_n = st["grounded_eval_n"]
        gr_rate = (st["grounded_ok_n"] / gr_n) if gr_n else 0.0
        summary[sc] = {
            "count": st["n"],
            "task1_crop_acc": round(crop_acc, 4),
            "task1_category_acc": round(cat_acc, 4),
            "task1_category_macro_f1": round(cat_f1, 4),
            "task2_abstention_rate": round(ab_rate, 4) if ab_exp else None,
            "task2_groundedness_rate": round(gr_rate, 4) if gr_n else None,
            "task2_kvk_or_kcc_rate": round(st["help_n"] / n, 4),
        }
        print(
            f"  {sc}: crop_acc={crop_acc:.2%} | cat_f1={cat_f1:.3f} | "
            f"abstain={ab_rate:.2%} | grounded={gr_rate:.2%}"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"baseline": "rule_keyword", "summary": summary}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()