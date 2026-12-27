"""kai_results_v2.json 진단: 어디서 왜 틀리는지.  사용: python diagnose.py [json경로]"""
import json, re, sys, collections as C

def ext(t):
    t = t.strip().upper()
    if re.match(r"^[\(\[\*]*[A-J]\s*[,/&]\s*[A-J]\b", t): return ""
    m = re.match(r"^[\(\[\*]*([A-J])(?![A-Z])", t) or re.search(r"정답\s*[:은는]?\s*[\(\[\*]*([A-J])(?![A-Z])", t)
    return m.group(1) if m else ""

def nopt(p):
    return len(set(re.findall(r"^([A-J])[\.:]\s", p, re.M)))

path = sys.argv[1] if len(sys.argv) > 1 else "kai_results_v2.json"
d = json.load(open(path, encoding="utf-8"))
for model, tasks in d.items():
    print(f"\n######## {model}")
    for task, ss in tasks.items():
        if task == "Ko-IFEval" or not ss: continue
        n = len(ss)
        ok = [ext(s["raw"]) == s["gold"] for s in ss]
        k = C.Counter(nopt(s["prompt"]) for s in ss).most_common(1)[0][0]
        chance = 1 / k if k else float("nan")
        pred = C.Counter(ext(s["raw"]) for s in ss)
        gold = C.Counter(s["gold"] for s in ss)
        top, topn = pred.most_common(1)[0]
        print(f"\n[{task}] 정확도 {sum(ok)/n:.3f} | 보기 {k}개 → 무작위 {chance:.2f} | n={n}")
        print("  정답 분포:", dict(sorted(gold.items())))
        print("  예측 분포:", dict(sorted(pred.items())), f"→ 최빈 '{top}' {topn/n:.0%}")
        # 길이별
        L = sorted(range(n), key=lambda i: len(ss[i]["prompt"]))
        t = n // 3
        for nm, idx in [("짧은 문항", L[:t]), ("중간", L[t:2*t]), ("긴 문항", L[2*t:])]:
            print(f"  {nm}: {sum(ok[i] for i in idx)/len(idx):.3f}", end="")
        print()
        cls = C.defaultdict(list)
        for s, o in zip(ss, ok):
            if s.get("class"): cls[s["class"]].append(o)
        for c, v in sorted(cls.items(), key=lambda x: -len(x[1])):
            print(f"  분류 {c}: {sum(v)/len(v):.2f} (n={len(v)})")