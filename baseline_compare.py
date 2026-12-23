import os
import re
import json
import time
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

# =========================================================
# 1. 설정 (필요에 따라 모델 ID / 샘플 수만 조정)
# =========================================================
MODELS = {
    "qwen3_5_4b": "Qwen/Qwen3.5-4B",          # 환경에 따라 Instruct/Base ID 확인
    "gemma4_e4b": "google/gemma-4-E4B-it",     # 또는 리포지토리의 정확한 E4B ID
}

DATASETS = [
    {"name": "KMMLU-Pro",        "repo": "LGAI-EXAONE/KMMLU-Pro",                 "kind": "mcq"},
    {"name": "CLIcK",            "repo": "EunsuKim/CLIcK",                        "kind": "mcq"},
    {"name": "KoBALT-700",       "repo": "snunlp/KoBALT-700",                     "kind": "mcq"},
    {"name": "Ko-IFEval",        "repo": "thunder-research-group/SNU_Ko-IFEval",  "kind": "ifeval"},
    {"name": "Ko-MuSR-murder",   "repo": "thunder-research-group/SNU_Ko-MuSR",    "kind": "mcq", "config": "murder_mysteries"},
    {"name": "Ko-MuSR-object",   "repo": "thunder-research-group/SNU_Ko-MuSR",    "kind": "mcq", "config": "object_placements"},
    {"name": "Ko-MuSR-team",     "repo": "thunder-research-group/SNU_Ko-MuSR",    "kind": "mcq", "config": "team_allocation"},
]
MAX_SAMPLES = 150          # 빠른 비교용. 전체 평가 시 None으로 변경
MAX_NEW_TOKENS = 256       # Ko-IFEval 기준 상한 (MCQ는 아래에서 8로 분기)
MCQ_MAX_NEW_TOKENS = 8     # 객관식 생성 토큰 상한
SEED = 42
OUT_PATH = "/content/drive/MyDrive/kai_baseline_results.json" if os.path.exists("/content/drive/MyDrive") else "./kai_baseline_results.json"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# =========================================================
# 2. 데이터셋 로더 & 정규화
# =========================================================
def pick_split(ds_dict):
    for s in ["test", "validation", "val", "dev", "train"]:
        if s in ds_dict:
            return ds_dict[s]
    first_key = list(ds_dict.keys())[0]
    return ds_dict[first_key]

def normalize_mcq(row):
    q = row.get("question") or row.get("input") or row.get("prompt") or ""
    options = row.get("options") or row.get("choices") or row.get("candidates")
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except Exception:
            options = [x.strip() for x in options.split("\n") if x.strip()]
    if not options:
        # A/B/C/D 컬럼 형태 대응
        opts = [row.get(k) for k in ["A", "B", "C", "D", "E"] if row.get(k) is not None]
        options = opts

    ans = row.get("answer") or row.get("label") or row.get("gold")
    if isinstance(ans, int):
        ans_letter = chr(ord("A") + ans)
    else:
        s = str(ans).strip().upper()
        m = re.search(r"[A-E]", s)
        ans_letter = m.group(0) if m else s

    opt_lines = "\n".join(f"{chr(ord('A')+i)}. {o}" for i, o in enumerate(options or []))
    prompt = (
        "다음 객관식 문제를 풀고 정답 알파벳(예: A, B, C, D)만 출력하세요.\n\n"
        f"문제: {q}\n"
        f"{opt_lines}\n\n"
        "정답:"
    )
    return {"prompt": prompt, "answer": ans_letter, "kind": "mcq"}

def normalize_ifeval(row):
    prompt = row.get("prompt") or row.get("instruction") or row.get("input") or ""
    kwargs = row.get("kwargs")
    instruction_id = row.get("instruction_id_list") or row.get("instruction_id")
    return {
        "prompt": prompt,
        "answer": None,
        "kind": "ifeval",
        "meta": {"instruction_id": instruction_id, "kwargs": kwargs},
    }

def load_normalized_dataset(cfg):
    token = os.environ.get("HF_TOKEN")
    try:
        if "config" in cfg:
            raw = load_dataset(cfg["repo"], cfg["config"], token=token)
        else:
            raw = load_dataset(cfg["repo"], token=token)
        ds = pick_split(raw)
    except Exception as e:
        return None, f"LOAD_ERROR: {e}"

    ds = ds.shuffle(seed=SEED)
    if MAX_SAMPLES is not None:
        ds = ds.select(range(min(MAX_SAMPLES, len(ds))))

    items = []
    for row in ds:
        if cfg["kind"] == "mcq":
            item = normalize_mcq(row)
            if item["prompt"] and item["answer"]:
                items.append(item)
        else:
            item = normalize_ifeval(row)
            if item["prompt"]:
                items.append(item)
    return items, None

# =========================================================
# 3. 채점기 (단순·재현성 우선)
# =========================================================
def extract_choice(text):
    text = text.strip().upper()
    m = re.search(r"\b([A-E])\b", text)
    if m:
        return m.group(1)
    m = re.search(r"([A-E])", text)
    return m.group(1) if m else ""

def simple_ifeval_proxy(text, meta):
    """
    공식 instruction_following_eval 전체 검증기 대신 쓰는 1차 프록시:
    - 비어있지 않은 응답 여부
    - JSON/리스트/불릿 등 기본 형식 준수 힌트 확인용
    정식 제출 전에는 반드시 공식 Ko-IFEval 채점기를 별도 실행하세요.
    """
    stripped = text.strip()
    non_empty = 1.0 if len(stripped) > 0 else 0.0
    inst_str = str(meta.get("instruction_id", "")).lower()
    fmt_ok = 1.0
    if "json" in inst_str:
        try:
            json.loads(stripped)
        except Exception:
            fmt_ok = 0.0
    return 0.5 * non_empty + 0.5 * fmt_ok

def save_results(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)

# =========================================================
# 4. 모델 로드 & 평가 루프
# =========================================================
def load_model_4bit(model_id):
    token = os.environ.get("HF_TOKEN")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=token,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model

@torch.inference_mode()
def generate_one(tokenizer, model, prompt, max_new_tokens):
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,          # 결정론적 베이스라인
        temperature=1.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0][input_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

def main():
    # 데이터 미리 로드
    loaded = {}
    for cfg in DATASETS:
        items, err = load_normalized_dataset(cfg)
        loaded[cfg["name"]] = (items, err)
        status = f"{len(items)} samples" if not err else err
        print(f"[DATA] {cfg['name']}: {status}")

    results = {}
    if os.path.exists(OUT_PATH):
        try:
            with open(OUT_PATH, "r", encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            results = {}

    for alias, model_id in MODELS.items():
        print(f"\n==================== {alias} ({model_id}) ====================")
        t0 = time.time()
        try:
            tokenizer, model = load_model_4bit(model_id)
        except Exception as e:
            print(f"[MODEL_ERROR] {alias}: {e}")
            results[alias] = {"error": str(e)}
            save_results(OUT_PATH, results)
            continue

        model_res = results.get(alias) if isinstance(results.get(alias), dict) else {}
        model_res.setdefault("model_id", model_id)
        model_res.setdefault("tasks", {})
        model_res.setdefault("errors", [])
        results[alias] = model_res

        for cfg in DATASETS:
            name = cfg["name"]
            items, err = loaded[name]
            if err or not items:
                model_res["tasks"][name] = None
                model_res["errors"].append(f"{name}: {err or 'EMPTY'}")
                save_results(OUT_PATH, results)
                continue

            max_tokens = MCQ_MAX_NEW_TOKENS if cfg["kind"] == "mcq" else MAX_NEW_TOKENS
            scores = []
            parse_ok = 0
            for it in tqdm(items, desc=f"{alias}/{name}", leave=False):
                pred_text = generate_one(tokenizer, model, it["prompt"], max_tokens)
                if it["kind"] == "mcq":
                    pred_lbl = extract_choice(pred_text)
                    if pred_lbl:
                        parse_ok += 1
                    scores.append(1.0 if pred_lbl == it["answer"] else 0.0)
                else:
                    s = simple_ifeval_proxy(pred_text, it["meta"])
                    scores.append(s)
                    if s > 0:
                        parse_ok += 1

            acc = sum(scores) / len(scores)
            model_res["tasks"][name] = {
                "score": round(acc, 4),
                "parse_rate": round(parse_ok / len(scores), 4),
                "n": len(scores),
            }
            save_results(OUT_PATH, results)
            print(f"  - {name:12s}: score={acc:.4f} | parse={parse_ok/len(scores):.2%} (n={len(scores)})")

        model_res["elapsed_sec"] = round(time.time() - t0, 1)
        save_results(OUT_PATH, results)

        # VRAM 해제
        del model
        del tokenizer
        torch.cuda.empty_cache()

    save_results(OUT_PATH, results)
    print(f"\nSaved to {OUT_PATH}")

    # 요약 표 출력
    task_names = [d["name"] for d in DATASETS]
    header = f"{'Model':15s} | " + " | ".join(f"{t:10s}" for t in task_names)
    print("\n" + header)
    print("-" * len(header))
    for alias, res in results.items():
        if "tasks" not in res:
            print(f"{alias:15s} | ERROR")
            continue
        cells = []
        for t in task_names:
            info = res["tasks"].get(t)
            cells.append(f"{info['score']:10.4f}" if isinstance(info, dict) else f"{'N/A':10s}")
        print(f"{alias:15s} | " + " | ".join(cells))

if __name__ == "__main__":
    main()