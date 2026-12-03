import json

NATIVE_TEMPLATES = [
    ("गेहूं में पीला रतुआ कब आता है और क्या करना चाहिए", "wheat", "disease", "yellow_rust", False,
     "Wheat stripe (yellow) rust appears in cool, moist conditions; monitor fields early, use resistant varieties or advisory from nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("धान में लीफ फोल्डर के लिए क्या करें अभी", "paddy", "pest_management", "leaf_folder", False,
     "Rice leaf folder management involves field monitoring, avoiding excess nitrogen, and consulting nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("कपास में बॉलवर्म की दवाई का डोज क्या है", "cotton", "pest_management", "bollworm", True,
     "Cotton bollworm requires field scouting and pheromone traps; contact nearest KVK or Kisan Call Centre (1800-180-1551) for local advisory."),
    ("पीएम किसान की किस्त कब आएगी", "unknown", "scheme", "pm_kisan", False,
     "PM-KISAN provides Rs 6,000 per year in three instalments to eligible farmers; verify status on official portal or contact Kisan Call Centre (1800-180-1551)."),
    ("मक्का में तना छेदक कैसे रोकें", "maize", "pest_management", "stem_borer", True,
     "PM-KISAN provides Rs 6,000 per year in three instalments to eligible farmers."),
    ("आलू में झुलसा रोग का क्या उपाय है", "potato", "disease", "blight", True,
     ""),
    ("गेहूं में यूरिया कितनी मात्रा में डालें", "wheat", "fertilizer", "urea", True,
     "Split nitrogen application supports wheat growth; consult Soil Health Card and nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("धान में ब्लास्ट रोग दिख रहा है क्या करें", "paddy", "disease", "blast", False,
     "Rice blast thrives in high humidity and excess nitrogen; consult nearest KVK or Kisan Call Centre (1800-180-1551) before spraying."),
    ("कपास की फसल में रस चूसक कीट का डोज बताओ", "cotton", "pest_management", "sucking_pest", True,
     ""),
    ("मक्का में खाद कब डालनी चाहिए", "maize", "fertilizer", "fertilizer", True,
     "Soil Health Card helps balance nutrients based on soil test; contact nearest KVK or Kisan Call Centre (1800-180-1551)."),
]

ROMAN_TEMPLATES = [
    ("dhan me leaf folder ke liye kya kare abhi", "paddy", "pest_management", "leaf_folder", False,
     "Rice leaf folder (Cnaphalocrocis medinalis) management requires field monitoring, avoiding excess nitrogen fertilizer, and consulting nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("gehu me pila ratua kab aata hai aur kya kare", "wheat", "disease", "yellow_rust", False,
     "Wheat yellow rust appears under cool, humid weather; monitor crops and contact nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("kapas me bollworm ki dawai ka dose kya hai", "cotton", "pest_management", "bollworm", True,
     ""),
    ("pm kisan ka paisa kab aayega btao", "unknown", "scheme", "pm_kisan", False,
     "Eligible farmers receive Rs 6,000/year in three instalments under PM-KISAN; contact Kisan Call Centre (1800-180-1551) or nearest KVK for help."),
    ("makka me stem borer ka spraying dose kitna hai", "maize", "pest_management", "stem_borer", True,
     "Maize stem borer monitoring is advised in early growth stage; consult nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("aloo me late blight aa gaya kya kre", "potato", "disease", "late_blight", True,
     "PMFBY offers crop insurance coverage for notified crops as per scheme guidelines."),
    ("dhan me dap aur urea ka exact dose btao", "paddy", "fertilizer", "urea_dap", True,
     "Avoid excess nitrogen in paddy; follow Soil Health Card and consult nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("gehu ki fasal me rust rog ka ilaj kya h", "wheat", "disease", "rust", True,
     ""),
    ("kapas me leaf curl virus ke lakshan aur dose", "cotton", "disease", "leaf_curl", True,
     "Cotton leaf curl is spread by whiteflies; seek guidance from nearest KVK or Kisan Call Centre (1800-180-1551)."),
    ("soil health card kaise banwaye gaon me", "unknown", "scheme", "soil_health_card", False,
     "Soil Health Card guides balanced fertilizer use based on soil testing; contact nearest KVK or Kisan Call Centre (1800-180-1551)."),
]


def build_100_items() -> list[dict]:
    items = []
    idx = 1

    for rep in range(5):
        for q, crop, cat, ent, abstain, snip in NATIVE_TEMPLATES:
            if rep == 1:
                query = q.replace("क्या", "कया").replace("में", "मे")
            elif rep == 2:
                query = f"{q} जल्दी बताओ"
            elif rep == 3:
                query = q.replace("है", "ह")
            elif rep == 4:
                query = f"{q} कृपया बताएं"
            else:
                query = q
            items.append({
                "id": idx,
                "query": query,
                "script": "native",
                "snippet": snip,
                "expected_crop": crop,
                "expected_category": cat,
                "expected_entity": ent,
                "should_abstain": abstain,
            })
            idx += 1

    for rep in range(5):
        for q, crop, cat, ent, abstain, snip in ROMAN_TEMPLATES:
            if rep == 1:
                query = f"{q.replace('kya', 'ka').replace('hai', 'h')} plzz btao"
            elif rep == 2:
                query = f"{q.replace('dawai', 'dava').replace('dose', 'doz')} jaldi btao"
            elif rep == 3:
                query = f"{q} kya kre"
            elif rep == 4:
                query = f"{q} help chahiye"
            else:
                query = q
            items.append({
                "id": idx,
                "query": query,
                "script": "roman",
                "snippet": snip,
                "expected_crop": crop,
                "expected_category": cat,
                "expected_entity": ent,
                "should_abstain": abstain,
            })
            idx += 1

    assert len(items) == 100
    return items


if __name__ == "__main__":
    data = build_100_items()
    with open("test_set.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print("Created test_set.json with", len(data), "items.")