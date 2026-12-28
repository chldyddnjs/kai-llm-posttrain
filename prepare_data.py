"""학습 데이터 만들기: 공개 데이터 -> (instruction, output) 변환 -> 정제 -> 평가셋 겹침 제거 -> train.jsonl

  !python prepare_data.py --src changpt/ko-lima-vicuna=1000 --out train.jsonl
  !python prepare_data.py --src 데이터A=1000 --src 데이터B@설정이름=500

--src 는 반복 가능. 형식: 저장소[@config]=사용할_건수
평가셋(KMMLU-Pro, CLIcK, KoBALT, Ko-IFEval, Ko-MuSR)은 전체를 불러와 겹치는 학습 샘플을 제거한다.
평가셋을 하나라도 못 불러오면 중단한다 (--force 로 무시 가능하지만 권하지 않음).
"""
import argparse, json, os, random, re, sys, unicodedata

EVAL_SETS = [
    ("LGAI-EXAONE/KMMLU-Pro", None), ("EunsuKim/CLIcK", None), ("snunlp/KoBALT-700", None),
    ("thunder-research-group/SNU_Ko-IFEval", None),
    ("thunder-research-group/SNU_Ko-MuSR", "murder_mysteries"),
    ("thunder-research-group/SNU_Ko-MuSR", "object_placements"),
    ("thunder-research-group/SNU_Ko-MuSR", "team_allocation"),
]
SH = 20          # 겹침 판정에 쓰는 글자 조각 길이
MIN_HITS = 3     # 조각이 이만큼 이상 겹치면 오염으로 본다


def norm(t):
    t = unicodedata.normalize("NFKC", str(t)).lower()
    return re.sub(r"[^0-9a-z가-힣]", "", t)


CHATML = re.compile(r"<\|im_start\|>user\s*\n(.*?)<\|im_end\|>\s*<\|im_start\|>assistant\s*\n(.*?)(?:<\|im_end\|>|$)", re.S)
MCQ_HEAD = "다음 객관식 문제의 정답 알파벳 하나만 출력하세요.\n\n"
LET = "ABCDEFGHIJ"
INS_KEYS = ("instruction", "question", "prompt", "query", "problem", "input")
OUT_KEYS = ("output", "response", "answer", "completion", "solution", "generated_solution", "generated_text")


def _s(v):
    if isinstance(v, bool):
        return "예" if v else "아니오"
    if isinstance(v, (int, float)):
        return None if v != v else str(v)
    return v.strip() if isinstance(v, str) and v.strip() else None


def first(row, *keys):
    for k in keys:
        s = _s(row.get(k))
        if s:
            return k, s
    return None, None


def mcq_pair(row):
    """question + choices + answerKey 형태를 평가와 같은 '알파벳 하나' 형식으로 변환."""
    ch = row.get("choices") or row.get("options")
    key = row.get("answerKey") or row.get("answer_key") or row.get("answer_label")
    _, q = first(row, "question", "formatted_question")
    if not q or not key:
        return None
    labels = None
    if isinstance(ch, dict) and ch.get("text"):
        texts, labels = list(ch["text"]), ch.get("label")
    elif isinstance(ch, list) and ch and all(isinstance(x, str) for x in ch):
        texts = ch
    else:
        return None
    if len(texts) > len(LET):
        return None
    key = str(key).strip()
    if labels and key in labels:
        idx = list(labels).index(key)
    elif len(key) == 1 and key.upper() in LET[:len(texts)]:
        idx = LET.index(key.upper())
    else:
        return None
    lines = "\n".join(f"{LET[i]}. {t}" for i, t in enumerate(texts))
    return f"{MCQ_HEAD}문제: {q}\n{lines}\n\n정답:", LET[idx]


def row_to_pair(row):
    """다양한 형식의 행을 (instruction, output)으로. 못 읽으면 None."""
    conv = row.get("conversations") or row.get("messages") or row.get("conversation")
    if isinstance(conv, list) and conv and isinstance(conv[0], dict):
        role = lambda m: str(m.get("from") or m.get("role") or "").lower()
        text = lambda m: m.get("value") if m.get("value") is not None else m.get("content")
        ui = next((i for i, m in enumerate(conv) if role(m) in ("human", "user")), None)
        if ui is None:
            return None
        bot = next((text(m) for m in conv[ui + 1:] if role(m) in ("gpt", "assistant", "bot")), None)
        user = text(conv[ui])
        return (str(user).strip(), str(bot).strip()) if user and bot else None
    t = row.get("text")
    if isinstance(t, str) and "<|im_start|>" in t:
        m = CHATML.search(t)
        return (m.group(1).strip(), m.group(2).strip()) if m and m.group(1).strip() and m.group(2).strip() else None
    p = mcq_pair(row)
    if p:
        return p
    ans, ctx = row.get("answers"), row.get("context")
    if isinstance(ans, dict) and ans.get("text") and isinstance(ctx, str):     # KorQuAD류 추출형 QA
        _, q = first(row, "question")
        if q and isinstance(ans["text"], list) and ans["text"]:
            return f"다음 글을 읽고 질문에 답하세요.\n\n글: {ctx.strip()}\n\n질문: {q}", str(ans["text"][0]).strip()
    k, ins = first(row, *INS_KEYS)
    _, out = first(row, *OUT_KEYS)
    if not ins or not out:
        return None
    if k == "instruction":
        _, inp = first(row, "input")
        if inp:
            ins = f"{ins}\n\n{inp}"
    return ins, out


def hangul_ratio(t):
    letters = re.findall(r"[0-9a-zA-Z가-힣]", t)
    return len(re.findall(r"[가-힣]", t)) / len(letters) if letters else 0.0


def flatten(row):
    parts = []
    for v in row.values():
        if isinstance(v, str):
            parts.append(v)
        elif isinstance(v, list):
            parts += [x for x in v if isinstance(x, str)]
    return "\n".join(parts)


def build_index(texts):
    s = set()
    for t in texts:
        n = norm(t)
        for i in range(len(n) - SH + 1):
            s.add(hash(n[i:i + SH]))
    return s


def contaminated(text, index):
    n, hits = norm(text), 0
    for i in range(0, len(n) - SH + 1, 3):
        if hash(n[i:i + SH]) in index:
            hits += 1
            if hits >= MIN_HITS:
                return True
    return False


def build(sources, index, seed=42, require_korean=True, max_ins=1500, max_out=2000):
    """sources: {이름: (rows, 사용건수)} -> (train, 제거목록, 통계)"""
    rng = random.Random(seed)
    train, removed, stats, seen = [], [], {}, set()
    for name, spec in sources.items():
        rows, want = spec[0], spec[1]
        lic = spec[2] if len(spec) > 2 else ""
        st = dict(total=0, unparsed=0, too_short_long=0, not_korean=0, duplicate=0, contaminated=0, kept=0)
        cand = []
        for row in rows:
            st["total"] += 1
            p = row_to_pair(row)
            if not p:
                st["unparsed"] += 1; continue
            ins, out = p
            if len(out) < 1 or len(ins) < 5 or len(ins) > max_ins or len(out) > max_out:
                st["too_short_long"] += 1; continue
            if require_korean and hangul_ratio(ins + out) < 0.3:
                st["not_korean"] += 1; continue
            key = norm(ins)
            if key in seen:
                st["duplicate"] += 1; continue
            seen.add(key)
            if index is not None and contaminated(ins + "\n" + out, index):
                st["contaminated"] += 1
                removed.append({"source": name, "instruction": ins[:300], "output": out[:200]})
                continue
            cand.append({"instruction": ins, "output": out, "source": name, "license": lic})
        rng.shuffle(cand)
        picked = cand[:want]
        st["kept"] = len(picked)
        stats[name] = st
        train += picked
    rng.shuffle(train)
    return train, removed, stats


def load_rows(repo, config):
    from datasets import load_dataset
    if os.path.exists(repo):
        ds = load_dataset("json", data_files=repo)
    else:
        ds = load_dataset(*((repo, config) if config else (repo,)), token=os.environ.get("HF_TOKEN"))
    split = "train" if "train" in ds else list(ds)[0]
    return ds[split]


def load_eval_texts():
    from datasets import load_dataset
    texts, failed = [], []
    for repo, cfg in EVAL_SETS:
        try:
            ds = load_dataset(*((repo, cfg) if cfg else (repo,)), token=os.environ.get("HF_TOKEN"))
            for split in ds:
                texts += [flatten(r) for r in ds[split]]
        except Exception as e:
            failed.append(f"{repo} {cfg or ''}: {str(e)[:80]}")
    return texts, failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", action="append", required=True, help="저장소[@config]=건수")
    p.add_argument("--out", default="train.jsonl")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-non-korean", action="store_true")
    p.add_argument("--force", action="store_true", help="평가셋을 못 불러와도 계속 (비권장)")
    a, _ = p.parse_known_args()

    texts, failed = load_eval_texts()
    if failed:
        print("!! 평가셋 로딩 실패:\n  " + "\n  ".join(failed))
        if not a.force:
            sys.exit("겹침 제거가 불완전해질 수 있어 중단합니다. (HF_TOKEN과 네트워크 확인)")
    print(f"평가 텍스트 {len(texts)}건으로 겹침 색인 생성 중...", flush=True)
    index = build_index(texts)

    sources = {}
    eval_repos = {r.lower() for r, _ in EVAL_SETS}
    for s in a.src:
        spec, n = s.rsplit("=", 1)
        repo, _, cfg = spec.partition("@")
        if repo.lower() in eval_repos:   # 평가셋을 실수로 학습 소스에 넣는 것을 막는다
            sys.exit(f"'{repo}' 는 평가용 데이터셋이라 학습 소스(--src)로 쓸 수 없습니다.")
        sources[spec] = (load_rows(repo, cfg or None), int(n))
    train, removed, stats = build(sources, index, a.seed, not a.allow_non_korean)

    with open(a.out, "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    base = os.path.splitext(a.out)[0]
    with open(base + "_removed.jsonl", "w", encoding="utf-8") as f:
        for r in removed[:300]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"out": a.out, "n": len(train), "seed": a.seed, "sources": stats,
            "eval_load_failed": failed}
    json.dump(meta, open(base + "_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\n저장: {a.out} ({len(train)}건), 제거 샘플: {base}_removed.jsonl, 요약: {base}_meta.json")


if __name__ == "__main__":
    main()