"""한국어 벤치마크 평가 + 예측 비교 (Colab T4 기준)

  !python evaluate.py --schema          # 데이터셋 원본 컬럼 확인
  !python evaluate.py --limit 10        # 빠른 점검
  !python evaluate.py                   # 전체 평가 (모델별 150문항)
  !python evaluate.py --models gemma4_12b
  !python evaluate.py --adapter /content/drive/MyDrive/kai_lora   # LoRA 평가 (--models 첫 모델에 적용)

결과: kai_results_v2.json, compare.xlsx
"""
import argparse, gc, json, os, re, unicodedata
import pandas as pd
from tqdm.auto import tqdm

MODELS = {
    "qwen3_5_4b": "Qwen/Qwen3.5-4B",
    "gemma4_e4b": "google/gemma-4-E4B-it",
    "gemma4_12b": "google/gemma-4-12B-it",
}
# Com2-main(ko), HLE(Ko)는 저장소 경로를 확인한 뒤 여기에 추가
DATASETS = [
    ("KMMLU-Pro", "LGAI-EXAONE/KMMLU-Pro", None, "mcq"),
    ("CLIcK", "EunsuKim/CLIcK", None, "mcq"),
    ("KoBALT-700", "snunlp/KoBALT-700", None, "kobalt"),
    ("Ko-IFEval", "thunder-research-group/SNU_Ko-IFEval", None, "ifeval"),
    ("Ko-MuSR-murder", "thunder-research-group/SNU_Ko-MuSR", "murder_mysteries", "mcq"),
    ("Ko-MuSR-object", "thunder-research-group/SNU_Ko-MuSR", "object_placements", "mcq"),
    ("Ko-MuSR-team", "thunder-research-group/SNU_Ko-MuSR", "team_allocation", "mcq"),
]
LETTERS = "ABCDEFGHIJ"
MAX_TOKENS = {"mcq": 16, "kobalt": 16, "qa": 64, "ifeval": 1024}
SEED = 42
DRIVE = "/content/drive/MyDrive"
OUT_DIR = DRIVE if os.path.isdir(DRIVE) else "."


def first(row, *keys):
    for k in keys:
        v = row.get(k)
        if v is not None and v != "":
            return v
    return None


def get_options(row):
    opts = first(row, "options", "choices", "candidates")
    if isinstance(opts, str):
        try:
            opts = json.loads(opts)
        except json.JSONDecodeError:
            opts = [x.strip() for x in opts.split("\n") if x.strip()]
    if opts:
        return list(opts)
    return [row[k] for k in LETTERS if row.get(k) not in (None, "")]


def raw_gold(row):
    """(정답값, 컬럼명). answer_index는 0부터 시작하는 인덱스로 본다."""
    for k in ["answer_index", "answer", "Answer", "solution", "label", "gold"]:
        if row.get(k) not in (None, ""):
            return row[k], k
    return None, None


def index_base(rows):
    """숫자 정답이 0부터인지 1부터인지 데이터셋 전체를 보고 판단."""
    nums = [int(g) for g, _ in map(raw_gold, rows) if str(g).strip().isdigit()]
    return 0 if not nums or 0 in nums else 1


def gold_letter(row, options, base):
    gold, key = raw_gold(row)
    if gold is None:
        return ""
    s = str(gold).strip()
    n = len(options)
    if key == "answer_index":
        base = 0
    else:
        for i, o in enumerate(options):      # 보기 본문과 일치
            if str(o).strip() == s:
                return LETTERS[i]
    if s.isdigit():
        i = int(s) - base
        return LETTERS[i] if 0 <= i < n else ""
    m = re.fullmatch(r"\(?([A-J])\)?\.?", s.upper())
    return m.group(1) if m and LETTERS.index(m.group(1)) < n else ""


def normalize_row(row, kind, base):
    meta = {"class": str(first(row, "Class", "class", "category") or "")}
    if kind == "ifeval":
        return {**meta, "prompt": first(row, "prompt", "instruction", "input"), "gold": None,
                "instruction": str(first(row, "instruction_id_list", "instruction_id"))}
    q = first(row, "question", "Question", "input", "prompt") or ""
    ctx = first(row, "paragraph", "context", "narrative", "story")
    ctx = f"지문: {ctx}\n\n" if ctx else ""
    if kind == "mcq":
        options = get_options(row)
        lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
        return {**meta, "gold": gold_letter(row, options, base),
                "prompt": "다음 객관식 문제의 정답 알파벳 하나만 출력하세요.\n\n"
                          f"{ctx}문제: {q}\n{lines}\n\n정답:"}
    if kind == "kobalt":
        gold, _ = raw_gold(row)
        g = str(gold or "").strip().upper()
        return {**meta, "gold": g[:1] if g[:1] in LETTERS else "",
                "prompt": f"{ctx}{q}\n\n보기 중 정답 알파벳 하나만 출력하세요. 설명이나 다른 글자는 쓰지 마세요.\n\n정답:"}
    gold, _ = raw_gold(row)
    return {**meta, "gold": str(gold or "").strip(),
            "prompt": f"다음 질문에 설명 없이 정답만 짧게 쓰세요.\n\n{ctx}문제: {q}\n정답:"}


def load_items(repo, config, kind, limit):
    from datasets import load_dataset
    args = (repo, config) if config else (repo,)
    raw = load_dataset(*args, token=os.environ.get("HF_TOKEN"))
    split = next((s for s in ["test", "validation", "dev", "train"] if s in raw), list(raw)[0])
    ds = raw[split]
    base = index_base(ds) if kind == "mcq" else 0
    ds = ds.shuffle(seed=SEED).select(range(min(limit, len(ds))))
    items = [normalize_row(r, kind, base) for r in ds]
    valid = [x for x in items if x["prompt"] and (kind == "ifeval" or x["gold"])]
    print(f"[DATA] {repo} {config or ''}: {len(valid)}/{len(items)} 사용, 숫자정답 시작={base}")
    if len(valid) < len(items):
        print(f"  !! 정답/문제를 못 읽은 행이 있음. 컬럼: {ds.column_names}")
    return valid


def extract_choice(text):
    t = text.strip().upper()
    if re.match(r"^[\(\[\*]*[A-J]\s*[,/&]\s*[A-J]\b", t):   # "A, C, D" 같은 복수 나열은 오답
        return ""
    m = (re.match(r"^[\(\[\*]*([A-J])(?![A-Z])", t)
         or re.search(r"정답\s*[:은는]?\s*[\(\[\*]*([A-J])(?![A-Z])", t))
    return m.group(1) if m else ""


def norm_text(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c for c in s if c.isalnum())


def score(kind, gold, raw):
    if kind in ("mcq", "kobalt"):
        pred = extract_choice(raw)
        return pred, float(pred == gold)
    if kind == "qa":
        pred = raw.strip().split("\n")[0]
        return pred, float(norm_text(pred) == norm_text(gold))
    return raw, None   # IFEval은 공식 채점기가 필요하므로 점수를 매기지 않음


def load_model(model_id, adapter=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    token = os.environ.get("HF_TOKEN")
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(model_id, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, token=token, quantization_config=cfg, device_map={"": 0})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


def generate(tok, model, prompt, max_new_tokens):
    import torch
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    inp = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def save(path, data):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(path + ".tmp", path)


def clean(v):
    if not isinstance(v, str):
        return v
    v = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v)[:32000]
    return "'" + v if v.startswith("=") else v


def export(results, path):
    df = pd.DataFrame([{"task": t, "idx": s["idx"], "model": m, **s}
                       for m, tasks in results.items() for t, ss in tasks.items() for s in ss])
    if df.empty:
        return print("저장된 예측이 없습니다.")
    summary = df.groupby(["task", "model"]).agg(
        n=("idx", "size"), score=("score", "mean"),
        parse_fail=("pred", lambda x: (x == "").mean())).round(4).reset_index()
    keys = ["task", "idx", "prompt", "gold"]
    wide = df.fillna({"gold": ""}).set_index(keys + ["model"])[["pred", "raw", "score"]].unstack("model")
    wide.columns = [f"{m}_{c}" for c, m in wide.columns]
    wide = wide.reset_index()
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for name, t in [("summary", summary), ("compare", wide)]:
            t.apply(lambda c: c.map(clean)).to_excel(w, sheet_name=name, index=False)
            w.sheets[name].freeze_panes = "A2"
    print(summary.to_string(index=False))
    print("Saved:", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--limit", type=int, default=150)
    p.add_argument("--adapter")
    p.add_argument("--tag", default="lora", help="LoRA 실험 이름. 결과 키가 모델+tag 로 저장됨")
    p.add_argument("--schema", action="store_true")
    p.add_argument("--ifeval", action="store_true", help="채점 없는 Ko-IFEval도 생성")
    a, _ = p.parse_known_args()   # Colab 셀의 -f 인자는 무시

    if a.schema:
        from datasets import load_dataset
        for name, repo, config, _ in DATASETS:
            try:
                ds = load_dataset(*((repo, config) if config else (repo,)), token=os.environ.get("HF_TOKEN"))
                row = ds[list(ds)[0]][0]
                print(f"\n== {name}", list(ds), {k: str(v)[:80] for k, v in row.items()})
            except Exception as e:
                print(f"\n== {name} LOAD_ERROR: {e}")
        return

    data = {}
    for name, repo, config, kind in DATASETS:
        if kind == "ifeval" and not a.ifeval:
            continue
        try:
            data[name] = (kind, load_items(repo, config, kind, a.limit))
        except Exception as e:
            print(f"[DATA_ERROR] {name}: {e}")

    out = os.path.join(OUT_DIR, "kai_results_v2.json")
    results = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            results = json.load(f)

    for i, alias in enumerate(a.models):
        adapter = a.adapter if i == 0 else None
        key = f"{alias}+{a.tag}" if adapter else alias
        res = results.setdefault(key, {})
        # 같은 문항으로 끝낸 과제는 건너뜀. LoRA는 다시 학습했을 수 있어 항상 새로 평가
        todo = [n for n, (_, items) in data.items() if adapter or
                [s["prompt"] for s in res.get(n, [])] != [x["prompt"] for x in items]]
        if not todo:
            continue
        try:
            print(f"[LOAD] {key} 모델 로딩 중...", flush=True)
            tok, model = load_model(MODELS[alias], adapter)
            import torch
            print(f"[LOAD] 완료, GPU {torch.cuda.memory_allocated()/1e9:.1f}GB", flush=True)
        except Exception as e:
            print(f"[MODEL_ERROR] {key}: {e}")
            continue
        for name in todo:
            kind, items = data[name]
            samples = []
            try:
                for idx, it in enumerate(tqdm(items, desc=f"{key}/{name}")):
                    raw = generate(tok, model, it["prompt"], MAX_TOKENS[kind])
                    pred, sc = score(kind, it["gold"], raw)
                    samples.append({"idx": idx, **it, "raw": raw, "pred": pred, "score": sc})
            except Exception as e:   # OOM 등: 이 과제만 건너뜀
                print(f"[GEN_ERROR] {key}/{name}: {e}")
                continue
            res[name] = samples
            save(out, results)
            print(f"  {key} / {name} 완료 ({len(samples)})")
        del model, tok
        gc.collect()
        import torch
        torch.cuda.empty_cache()

    export(results, os.path.join(OUT_DIR, "compare.xlsx"))


if __name__ == "__main__":
    main()