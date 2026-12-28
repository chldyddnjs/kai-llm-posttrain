"""데이터셋 감사(audit) 파이프라인: 후보 데이터를 검사해 PASS/REVIEW/REJECT를 매기고, 통과한 것만 학습 파일로 합친다.

  1) 이름으로 저장소 찾기:   !python audit_datasets.py --find kullm-v2 DistilQwen
  2) datasets.csv 의 repo 칸에 저장소(또는 허깅페이스 링크)를 채운다
     (split 이 train 이 아닌 데이터는 split 칸에 이름을 적는다. 모르면 비워 두고 검사하면 '있는 split'이 출력됨)
  2-1) 안 읽히는 저장소는 컬럼/파일을 확인:  !python audit_datasets.py --peek 소유자/이름
  3) 검사:                   !python audit_datasets.py --audit datasets.csv
     일부만 재검사:          !python audit_datasets.py --audit datasets.csv --only 이름1,이름2
  4) audit_report.csv 를 열어 REVIEW 항목을 직접 확인하고, 써도 되면 decision 칸을 PASS로 고친다
  5) 합치기:                 !python audit_datasets.py --build audit_report.csv --out gemma4_12b_train.jsonl

주의: 자동 검사는 '확인할 것을 걸러주는' 도구다. 라이선스 해석과 샘플 품질은 사람이 최종 확인한다.
"""
import argparse, csv, itertools, json, os, random, re, statistics, sys
import prepare_data as P

ALLOW = {"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0", "bsd-3-clause", "bsd-2-clause", "odc-by", "cc-by-3.0", "cc-by-2.0", "cc-by-2.5", "unlicense"}
# 평가 벤치마크 이름이 들어간 저장소는 학습 후보에서 무조건 제외
EVAL_NAME = re.compile(r"kmmlu|kobalt|ifeval|musr|com2|(^|[-_/])click($|[-_])|(^|[-_/])hle($|[-_])", re.I)
SYNTH_HINT = re.compile(r"distil|synth|yisang|openthoughts|magpie|openmath|reasoning|rosetta|kullm|alpaca|orca|openchat", re.I)
FIELDS = ["name", "repo", "config", "split", "data_files", "revision", "decision", "reasons", "license", "license_note", "gated",
          "has_split", "splits", "columns", "sampled", "parsed_rate", "korean_rate", "p50_chars", "p90_chars", "long_rate",
          "dup_exact", "dup_near", "contam", "want", "targets", "note"]


def clean_repo(s):
    s = (s or "").strip()
    m = re.search(r"huggingface\.co/datasets/([^/\s]+/[^/\s?#]+)", s)
    return m.group(1) if m else s


def classify_license(lic):
    items = [lic] if isinstance(lic, str) else list(lic or [])
    if not items:
        return "REVIEW", "라이선스 표기 없음"
    notes = []
    for l in map(lambda x: str(x).lower(), items):
        if l in ALLOW:
            continue
        if "-nc" in l: notes.append(f"{l}: 비상업 조건")
        elif "-nd" in l: notes.append(f"{l}: 변형 배포 제한")
        elif "-sa" in l: notes.append(f"{l}: 동일조건 변경허락")
        else: notes.append(f"{l}: 확인 필요")
    return ("REVIEW", "; ".join(notes)) if notes else ("PASS", "")


def near_dup_rate(texts):
    """비슷한 문서 비율. datasketch가 있으면 MinHash, 없으면 앞 40자 기준."""
    keys = [P.norm(t) for t in texts]
    try:
        from datasketch import MinHash, MinHashLSH
        lsh, dup = MinHashLSH(threshold=0.8, num_perm=64), 0
        for i, k in enumerate(keys):
            m = MinHash(num_perm=64)
            for j in range(max(1, len(k) - 4)):
                m.update(k[j:j + 5].encode("utf-8"))
            if lsh.query(m):
                dup += 1
            else:
                lsh.insert(str(i), m)
        return dup / max(1, len(keys))
    except ImportError:
        seen, dup = set(), 0
        for k in keys:
            h = k[:40]
            dup += h in seen
            seen.add(h)
        return dup / max(1, len(keys))


def audit_rows(rows, index=None, tok=None, max_len=1024):
    """네트워크 없이 행 목록만으로 계산하는 지표."""
    pairs = [p for p in (P.row_to_pair(r) for r in rows) if p]
    n = len(rows)
    m = {"sampled": n, "parsed_rate": len(pairs) / max(1, n),
         "columns": "|".join(map(str, rows[0].keys())) if rows else ""}
    if not pairs:
        return m, pairs
    m["korean_rate"] = sum(P.hangul_ratio(a + b) >= 0.3 for a, b in pairs) / len(pairs)
    lens = sorted(len(a) + len(b) for a, b in pairs)
    m["p50_chars"], m["p90_chars"] = lens[len(lens) // 2], lens[int(len(lens) * 0.9)]
    if tok is not None:
        m["long_rate"] = sum(len(tok(a + b)["input_ids"]) > max_len for a, b in pairs) / len(pairs)
    else:   # 토큰 수 대신 글자 수로 어림 (2000자 초과는 대체로 1024토큰을 넘김)
        m["long_rate"] = sum(l > 2000 for l in lens) / len(lens)
    ins = [a for a, _ in pairs]
    m["dup_exact"] = 1 - len({P.norm(a) for a in ins}) / len(ins)
    m["dup_near"] = near_dup_rate([a + b for a, b in pairs])
    m["contam"] = (sum(P.contaminated(a + "\n" + b, index) for a, b in pairs) / len(pairs)) if index is not None else None
    return m, pairs


def decide(m, allow_non_korean=False):
    rej, rev = [], []
    if m.get("eval_name"): rej.append("평가 벤치마크 이름 포함")
    if m.get("error"): rej.append(f"로딩 실패: {m['error']}")
    if m.get("has_split") is False:
        rej.append(f"'{m.get('split') or 'train'}' split 없음 (있는 split: {m.get('splits') or '확인 불가'})")
    if m.get("sampled", 0) and not m.get("error"):
        if m["parsed_rate"] < 0.5: rej.append(f"형식을 절반 넘게 못 읽음 (컬럼: {m.get('columns') or '?'})")
        elif m["parsed_rate"] < 0.9: rev.append("형식 일부 못 읽음")
        if m["parsed_rate"] > 0:      # 읽은 행이 있을 때만 아래 검사
            if m.get("korean_rate") is not None and m["korean_rate"] < 0.5 and not allow_non_korean:
                rev.append("한국어 비율 낮음(영어/번역 데이터면 별도 표시)")
            c = m.get("contam")
            if c is None: rev.append("평가셋 겹침 미검사")
            elif c > 0.10: rej.append(f"평가셋과 겹침 {c:.0%}")
            elif c > 0.01: rev.append(f"평가셋과 겹침 {c:.1%}")
            if m.get("dup_near", 0) > 0.3 or m.get("dup_exact", 0) > 0.2: rev.append("중복 많음")
            if m.get("long_rate", 0) > 0.5: rev.append("절반 이상이 max-len을 넘길 가능성")
    if m.get("license_level") == "REVIEW": rev.append("라이선스: " + m.get("license_note", ""))
    if m.get("gated"): rev.append("접근 승인 필요(gated)")
    if m.get("synth"): rev.append("생성/증류 데이터 가능성: 만든 모델의 약관·정답 검증 확인")
    return ("REJECT" if rej else "REVIEW" if rev else "PASS"), "; ".join(rej + rev)


def hub_meta(repo, token):
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(repo, token=token)
    card = info.card_data.to_dict() if info.card_data else {}
    return {"license": card.get("license"), "gated": bool(info.gated)}


def _kw(data_files, revision):
    return {k: v for k, v in (("data_files", data_files or None), ("revision", revision or None)) if v}


def split_names(repo, config, token, data_files=None, revision=None):
    from datasets import get_dataset_split_names
    try:
        return get_dataset_split_names(repo, config or None, token=token, **_kw(data_files, revision))
    except Exception:
        return None


def stream_rows(repo, config, n, seed, token, split="train", data_files=None, revision=None):
    from datasets import load_dataset
    args = (repo, config) if config else (repo,)
    ds = load_dataset(*args, split=split, streaming=True, token=token,
                      **_kw(data_files, revision)).shuffle(seed=seed, buffer_size=5000)
    return list(itertools.islice(ds, n))


def audit_repo(spec, index, n, seed, tok, token, allow_non_korean):
    repo, config = spec["repo"], spec.get("config") or None
    split = (spec.get("split") or "train").strip()
    m = {"eval_name": bool(EVAL_NAME.search(repo)), "synth": bool(SYNTH_HINT.search(repo)), "split": split}
    if m["eval_name"]:
        return m
    try:
        meta = hub_meta(repo, token)
        m["gated"] = meta["gated"]
        m["license"] = meta["license"]
        m["license_level"], m["license_note"] = classify_license(meta["license"])
        sp = split_names(repo, config, token, spec.get("data_files"), spec.get("revision"))
        m["splits"] = ",".join(sp) if sp else ""
        m["has_split"] = None if sp is None else (split in sp)
        if m["has_split"] is False:
            return m
        rows = stream_rows(repo, config, n, seed, token, split, spec.get("data_files"), spec.get("revision"))
        if not rows:
            m["error"] = "행이 없음"
            return m
        stats, pairs = audit_rows(rows, index, tok)
        m.update(stats)
        m["samples"] = random.Random(seed).sample(pairs, min(5, len(pairs)))
    except Exception as e:
        m["error"] = str(e)[:200]
    return m


def read_specs(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("name") or "").strip() and not r["name"].startswith("#")]
    for r in rows:
        orig = (r.get("repo") or "").strip()
        r["repo"] = clean_repo(orig)
        if r["repo"] and not re.fullmatch(r"[\w.\-]+/[\w.\-]+", r["repo"]):
            r["bad_link"], r["repo"] = orig, ""      # 모델/컬렉션 링크 등 데이터셋 주소가 아님
    return rows


def fmt(v):
    if v is None: return ""
    if isinstance(v, float): return round(v, 4)
    if isinstance(v, (list, dict)): return json.dumps(v, ensure_ascii=False)
    return v


def load_report(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["name"]: r for r in csv.DictReader(f) if r.get("name")}


def save_report(path, specs, by_name):
    rows = [by_name[s["name"]] for s in specs if s["name"] in by_name]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    return rows


def run_audit(a):
    token = os.environ.get("HF_TOKEN")
    specs = read_specs(a.audit)
    only = {x.strip() for x in a.only.split(",")} if a.only else None
    todo = [s for s in specs if s["repo"] and (not only or s["name"] in only)]
    for s in specs:
        if not s["repo"] and (not only or s["name"] in only):
            why = (f"데이터셋 주소가 아님(모델/컬렉션 링크?): {s['bad_link'][:70]}" if s.get("bad_link")
                   else "repo가 비어 있음 (--find 로 찾아서 채우세요)")
            print(f"[건너뜀] {s['name']}: {why}")
    index = None
    if not a.skip_eval:
        texts, failed = P.load_eval_texts()
        if failed and not a.force:
            sys.exit("평가셋 로딩 실패:\n  " + "\n  ".join(failed) + "\n겹침 검사가 불완전해져 중단합니다.")
        print(f"평가 텍스트 {len(texts)}건으로 색인 생성...", flush=True)
        index = P.build_index(texts)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer, token=token)
    by_name = load_report("audit_report.csv") if only else {}     # --only 는 기존 판정표에 덮어쓰기(병합)
    sf = open("audit_samples.jsonl", "a" if only else "w", encoding="utf-8")
    for i, s in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {s['repo']}", flush=True)
        m = audit_repo(s, index, a.n, a.seed, tok, token, a.allow_non_korean)
        decision, reasons = decide(m, a.allow_non_korean)
        for p in m.pop("samples", []):
            sf.write(json.dumps({"repo": s["repo"], "instruction": p[0][:400], "output": p[1][:300]}, ensure_ascii=False) + "\n")
        sf.flush()
        row = {k: s.get(k, "") or "" for k in ("name", "repo", "config", "split", "data_files", "revision", "want", "targets", "note")}
        row.update({k: fmt(m[k]) for k in FIELDS if k in m and k not in ("name", "repo", "config", "split", "data_files", "revision", "want", "targets", "note")})
        row["license"] = json.dumps(m["license"], ensure_ascii=False) if m.get("license") is not None else ""
        row["split"] = row["split"] or m.get("split", "")
        row.update(decision=decision, reasons=reasons)
        by_name[s["name"]] = row
        save_report("audit_report.csv", specs, by_name)      # 하나 끝날 때마다 저장 (세션이 끊겨도 남음)
        print(f"   -> {decision}  {reasons}", flush=True)
    sf.close()
    rows = save_report("audit_report.csv", specs, by_name)
    c = {d: sum(r["decision"] == d for r in rows) for d in ("PASS", "REVIEW", "REJECT")}
    print(f"\n완료: {c}\n- audit_report.csv : 판정표 (REVIEW는 이유를 읽고 decision 칸을 직접 PASS/REJECT로 수정)"
          "\n- audit_samples.jsonl : 데이터셋별 무작위 샘플 5개. 반드시 눈으로 읽어 품질을 확인하세요.")


def run_build(a):
    token = os.environ.get("HF_TOKEN")
    ok = {"PASS"} | ({"REVIEW"} if a.include_review else set())
    specs = [r for r in read_specs(a.build) if r.get("decision") in ok and r["repo"]]
    if not specs:
        sys.exit("PASS인 데이터셋이 없습니다. audit_report.csv의 decision 칸을 확인하세요.")
    if a.include_review:
        print("!! REVIEW 데이터셋을 포함합니다. 라이선스와 품질을 직접 확인했는지 점검하세요.")
    texts, failed = P.load_eval_texts()
    if failed and not a.force:
        sys.exit("평가셋 로딩 실패로 중단:\n  " + "\n  ".join(failed))
    index = P.build_index(texts)
    sources = {}
    for s in specs:
        want = int(float(s.get("want") or 1000))
        rows = stream_rows(s["repo"], s.get("config") or None, min(max(want * 4, 2000), 100000), a.seed, token,
                           (s.get("split") or "train").strip(), s.get("data_files"), s.get("revision"))
        sources[s["repo"]] = (rows, want, s.get("license", ""))
    train, removed, stats = P.build(sources, index, a.seed, not a.allow_non_korean)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    share = {k: v["kept"] / max(1, len(train)) for k, v in stats.items()}
    for k, v in share.items():
        if v > 0.4:
            print(f"!! {k} 가 전체의 {v:.0%} 입니다. 한 데이터셋이 너무 큽니다. want 값을 조정하세요.")
    base = os.path.splitext(a.out)[0]
    json.dump({"n": len(train), "seed": a.seed, "sources": stats, "share": share},
              open(base + "_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\n저장: {a.out} ({len(train)}건). 각 행에 source/license 필드가 들어 있습니다.")


def run_peek(a):
    """저장소의 파일 목록과 컬럼, 첫 행을 보여준다. 왜 못 읽는지 확인할 때 사용."""
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    repo = clean_repo(a.peek)
    try:
        files = HfApi().list_repo_files(repo, repo_type="dataset", token=token, revision=a.revision or None)
        print(f"파일 {len(files)}개 (앞 30개):")
        for f in files[:30]:
            print("  ", f)
    except Exception as e:
        print("파일 목록 실패:", str(e)[:150])
    sp = split_names(repo, a.config, token, a.data_files, a.revision)
    print("split:", sp)
    split = a.split or ("train" if not sp or "train" in sp else sp[0])
    try:
        rows = stream_rows(repo, a.config, 3, 42, token, split, a.data_files, a.revision)
    except Exception as e:
        sys.exit("행 읽기 실패: " + str(e)[:300])
    for r in rows[:2]:
        print("\n컬럼과 값(앞부분):", {k: str(v)[:100] for k, v in r.items()})
        print("→ 학습 형식으로 읽힘:", P.row_to_pair(r) is not None)


def run_find(names):
    from huggingface_hub import HfApi
    for nm in names:
        print(f"\n== {nm}")
        try:
            for d in HfApi().list_datasets(search=nm, sort="downloads", limit=6):
                print(f"  {d.id}   (다운로드 {d.downloads})")
        except Exception as e:
            print("  검색 실패:", e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--find", nargs="+")
    p.add_argument("--peek", help="저장소 하나의 파일 목록/컬럼/첫 행 확인")
    p.add_argument("--config"); p.add_argument("--split"); p.add_argument("--data-files"); p.add_argument("--revision")
    p.add_argument("--audit")
    p.add_argument("--build")
    p.add_argument("--only", help="쉼표로 구분한 name 만 다시 검사하고 기존 판정표에 병합 (예: --only a,b)")
    p.add_argument("--out", default="gemma4_12b_train.jsonl")
    p.add_argument("--n", type=int, default=2000, help="데이터셋당 검사할 행 수")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", help="지정하면 실제 토큰 수로 길이를 검사 (예: google/gemma-4-E4B-it)")
    p.add_argument("--skip-eval", action="store_true", help="평가셋 겹침 검사 생략(점검용, 판정은 REVIEW가 됨)")
    p.add_argument("--allow-non-korean", action="store_true")
    p.add_argument("--include-review", action="store_true")
    p.add_argument("--force", action="store_true")
    a, _ = p.parse_known_args()
    if a.peek: run_peek(a)
    elif a.find: run_find(a.find)
    elif a.audit: run_audit(a)
    elif a.build: run_build(a)
    else: p.print_help()


if __name__ == "__main__":
    main()