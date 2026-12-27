"""두 실험(학습 전/후)의 결과를 같은 문항끼리 비교.

  !python compare_runs.py kai_results_v2.json gemma4_e4b gemma4_e4b+exp1

출력: 과제별 점수 변화, 통계적 의미(부호검정), 형식 깨짐 여부, 달라진 문항 CSV(changes_<new>.csv)
"""
import csv, json, re, sys
from collections import Counter
from math import comb


def ext(t):
    t = str(t).strip().upper()
    if re.match(r"^[\(\[\*]*[A-J]\s*[,/&]\s*[A-J]\b", t):
        return ""
    m = re.match(r"^[\(\[\*]*([A-J])(?![A-Z])", t) or re.search(r"정답\s*[:은는]?\s*[\(\[\*]*([A-J])(?![A-Z])", t)
    return m.group(1) if m else ""


def sign_test(fixed, broken):
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    if len(sys.argv) < 4:
        sys.exit("사용법: python compare_runs.py 결과.json 기준키 새키")
    path, bk, nk = sys.argv[1:4]
    d = json.load(open(path, encoding="utf-8"))
    for k in (bk, nk):
        if k not in d:
            sys.exit(f"'{k}' 없음. 있는 키: {list(d)}")
    changes, tot = [], [0, 0]
    print(f"기준: {bk}   새 실험: {nk}\n")
    print(f"{'과제':16s}{'기준':>7s}{'새':>7s}{'차이':>8s}{'고침':>6s}{'망침':>6s}{'p값':>7s}  판정 / 형식")
    for task, bs in d[bk].items():
        if task not in d[nk] or task == "Ko-IFEval":
            continue
        nmap = {s["prompt"]: s for s in d[nk][task]}
        pairs = [(b, nmap[b["prompt"]]) for b in bs if b["prompt"] in nmap and b.get("gold")]
        if not pairs:
            continue
        fixed = broken = bo = no = bf = nf = 0
        for b, n in pairs:
            bp, np_ = ext(b["raw"]), ext(n["raw"])
            bok, nok = bp == b["gold"], np_ == n["gold"]
            bo += bok; no += nok; bf += bp == ""; nf += np_ == ""
            if nok and not bok: fixed += 1
            if bok and not nok: broken += 1
            if bok != nok:
                changes.append({"task": task, "idx": b["idx"], "gold": b["gold"], "결과": "고침" if nok else "망침",
                                "기준_출력": b["raw"][:80], "새_출력": n["raw"][:80], "문제": b["prompt"][-200:]})
        n_ = len(pairs)
        p = sign_test(fixed, broken)
        verdict = "차이 불명" if p >= 0.05 else ("향상(유의)" if no > bo else "하락(유의)")
        fmt = f"파싱실패 {bf}->{nf}" + ("  !!형식 깨짐" if nf > bf + 2 else "")
        print(f"{task:16s}{bo/n_:7.3f}{no/n_:7.3f}{(no-bo)/n_:+8.3f}{fixed:6d}{broken:6d}{p:7.3f}  {verdict} / {fmt}")
        tot[0] += bo; tot[1] += no
    if changes:
        out = f"changes_{nk.replace('+', '_')}.csv"
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(changes[0]))
            w.writeheader(); w.writerows(changes)
        print(f"\n달라진 문항 {len(changes)}개 -> {out}  (엑셀로 열어 '기준_출력'과 '새_출력'을 직접 읽어 보세요)")
    print("\n읽는 법: p값이 0.05보다 작아야 우연이 아닐 가능성이 큽니다. 고침/망침 숫자가 작으면 점수 차이는 믿기 어렵습니다.")


if __name__ == "__main__":
    main()