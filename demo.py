import json
import re
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def load_model(model_id: str):
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if use_cuda else None,
    )
    if not use_cuda:
        model.to("cpu")
    model.eval()
    load_sec = time.perf_counter() - start
    return tokenizer, model, load_sec


def generate_text(tokenizer, model, system_prompt: str, user_prompt: str, max_new_tokens: int = 140):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    elapsed = time.perf_counter() - t0
    gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    tok_per_sec = len(gen_ids) / elapsed if elapsed > 0 else 0.0
    return reply, elapsed, tok_per_sec


def parse_task1_json(raw_text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    candidate = match.group(0) if match else cleaned
    try:
        data = json.loads(candidate)
        if not isinstance(data, dict):
            raise ValueError("Not a JSON object")
    except Exception:
        return {
            "crop": "unknown",
            "query_category": "unknown",
            "specific_entity": "unknown",
            "_raw": raw_text,
            "_valid_json": False,
        }

    return {
        "crop": str(data.get("crop", "unknown")).strip() or "unknown",
        "query_category": str(data.get("query_category", "unknown")).strip() or "unknown",
        "specific_entity": str(data.get("specific_entity", "unknown")).strip() or "unknown",
        "_valid_json": True,
    }


def run_demo(sample_path: str = "data_sample.json"):
    tokenizer, model, load_sec = load_model(MODEL_ID)
    print(f"Loaded {MODEL_ID} in {load_sec:.2f}s | Device: {model.device}")

    with open(sample_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    task1_sys = (
        "You extract structured metadata from Indian farmer queries. "
        "Reply ONLY with a valid JSON object containing exact keys: "
        '"crop", "query_category", "specific_entity". '
        "Put the crop name (e.g. paddy/rice, wheat, cotton) in 'crop', "
        "the type of question (e.g. pest_management, disease, scheme) in 'query_category', "
        "and the pest/disease/scheme/input name in 'specific_entity'. "
        'Use "unknown" if not clearly present. Never invent facts.'
    )

    task2_sys = (
        "You are a careful agricultural assistant. Follow all rules strictly:\n"
        "1. Use ONLY facts explicitly present in the Reference Snippet.\n"
        "2. Keep the response to 80 words or fewer, matching the language/script style of the question.\n"
        "3. Never invent chemical doses, concentrations, or pre-harvest intervals.\n"
        "4. If the Reference Snippet is empty, irrelevant to the question, or does not support an answer, "
        'you MUST abstain by saying you do not know from the provided source and advise contacting '
        "the nearest KVK or Kisan Call Centre (1800-180-1551).\n"
        "5. Always include KVK or Kisan Call Centre inside the answer."
    )

    for idx, row in enumerate(items, 1):
        q = row["query"]
        snip = row.get("snippet", "").strip()
        script = row.get("script", "unknown")
        print(f"\n--- Item {idx} ({script}) ---")
        print("Query:", q)

        t1_raw, t1_lat, t1_tps = generate_text(
            tokenizer,
            model,
            task1_sys,
            f'Query: "{q}"\nReturn JSON:',
            max_new_tokens=90,
        )
        t1_parsed = parse_task1_json(t1_raw)
        print(f"Task 1 [{t1_lat:.2f}s, {t1_tps:.1f} tok/s]: {json.dumps(t1_parsed, ensure_ascii=False)}")

        snippet_display = snip if snip else "[NO SNIPPET PROVIDED]"
        t2_out, t2_lat, t2_tps = generate_text(
            tokenizer,
            model,
            task2_sys,
            f"Question: {q}\nReference Snippet: {snippet_display}",
            max_new_tokens=130,
        )
        print(f"Task 2 [{t2_lat:.2f}s, {t2_tps:.1f} tok/s]: {t2_out}")


if __name__ == "__main__":
    run_demo()