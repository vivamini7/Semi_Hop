"""Manual review of the original five candidates on the fixed 86 OOV cases."""
import json
from pathlib import Path

p = Path(__file__).resolve().parent/"c1_pair_pilot"
rows = json.loads((p/"bound_cases.json").read_text(encoding="utf8"))
raw = p.parents[1]/"Rag_llm_policy/Data_preprocess/musique/data/musique_ans_v1.0_dev.jsonl"
with raw.open(encoding="utf8") as f:
    questions = {v["id"]:v for v in map(json.loads,f)}
# Candidate indices are one-based. Broad/partial matches count as missing.
equivalent = {12:1,15:1,17:1,19:1,38:1,65:3,132:1,134:5,135:1}
partial = {4:"설립자는 설립 시기가 아님",6:"director만으로 프로젝트·직무가 특정되지 않음",
34:"전쟁 개시 시점은 전쟁 기간과 다름",36:"대학 순위는 있으나 QS 기준 누락",
40:"배우를 찾지만 배역과 작품이 다름",51:"performer는 특정 영화의 특정 배역보다 넓음",
53:"배우/배우자는 있으나 작품 속 아내 배역 조건 누락",54:"작품과 배역 조건 누락",
57:"의미 설명은 약어의 완전한 명칭보다 넓음",69:"강의 합류 관계는 있으나 다른 강을 지정",
88:"일반 위치는 있으나 해당 성인과 바실리카의 연결 누락",
125:"해안 탐험자는 있으나 국적·후원국·방향 조건 누락",127:"인구는 있으나 기준연도 2017 누락"}
review = []
for i,r in enumerate(rows):
    if r["in_vocab"]:
        continue
    step = questions[r["id"]]["question_decomposition"][r["step"]-1]
    match = equivalent.get(i)
    review.append(dict(id=r["id"],step=r["step"],main=r["question"],original_subquestion=step["question"],
                       target=r["gold"],candidates=r["old"],equivalent_candidate=match,
                       result="표현 차이" if match else "관계 누락",
                       note=partial.get(i,"같은 관계·방향" if match else "요구한 관계를 나타내는 후보 없음")))
assert len(review)==86
(p/"review_86.json").write_text(json.dumps(review,ensure_ascii=False,indent=1),encoding="utf8")
print([(r["question"],r["resolved_pairs"],r["history"],r["bound"]) for i,r in enumerate(rows) if i==118])
