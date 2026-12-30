# C1 실험 실행 runbook (VS Code 기준)

> 짝 문서: [C1 선택기와 LLM 피드백 증류 실험 설계.md](./C1%20선택기와%20LLM%20피드백%20증류%20실험%20설계.md)
> 이 문서는 설계를 실제 코드와 명령으로 옮기는 순서입니다. 1부는 전체 파이프라인, 2부는 실험을 돌리는 순서와 gate입니다.
> 섹션 번호 `§`는 설계 문서의 번호입니다.

---

# 1부. 전체 과정

## 1.0 한눈에 보기

```
[원본 데이터] ─┐
[wiki-18 코퍼스 + E5 index] ─┼─> (1) 데이터 정규화 ─> (2) gold 청크 매핑 ─> (3) hop별 gold 쌍 ─> (4) 상태 생성
                                                                                    │
                          (5) 후보 생성기 (R 후보, B 후보) <──────────────────────────┘
                                   │
                          (6) Student 점수기 (ID 토큰 logit → p(r), p(b|r))
                                   │
      ┌──────────── (7) Round 0 SFT (gold CE) ──> (8) calibration (T, τ)
      │                                                   │
      │   ┌───────────────────────────────────────────────┘
      │   ▼
      │  (9) rollout: u_t > τ 이면 (10) Teacher 호출 ─> (11) 반사실 필터 ─> teacher label 저장
      │   │
      │   └─> (12) student 갱신 (gold CE + teacher KL) ─> (8) 재보정 ─> 다음 라운드
      │
      └──> (13) 평가: teacher-forced C1 지표, end-to-end, 호출률 곡선, baseline, ablation
```

## 1.1 VS Code 작업 환경

GPU 서버에서 돌린다고 가정합니다. 노트북의 VS Code는 편집기 역할만 합니다.

1. VS Code 확장 설치: **Remote - SSH**, **Python**, **Jupyter**(분석용), **YAML**
2. `Remote-SSH: Connect to Host`로 GPU 서버에 접속하고 프로젝트 폴더를 엽니다.
3. 긴 작업은 VS Code 터미널에서 바로 돌리지 말고 `tmux` 세션 안에서 돌립니다. SSH가 끊겨도 학습이 유지됩니다.
4. `.vscode/launch.json`에 각 스크립트의 디버그 설정을 넣어 두면, 작은 샘플(`--limit 20`)로 중단점을 걸고 확인하기 좋습니다. 예시는 §1.15에 있습니다.

권장 하드웨어 (설계 §8 기준)
- A100/H100 80GB 최소 1장 (student 학습·추론, E5 index), teacher용으로 4장 추가 (72B bf16). 개발 단계는 32B teacher 1–2장으로 충분합니다.
- RAM 128GB 이상 권장 (index를 CPU에 올릴 경우 필수), 디스크 500GB

## 1.2 디렉터리 구조

```
c1-loop/
├── README.md
├── pyproject.toml / requirements.txt
├── configs/
│   ├── base.yaml              # 경로, 모델, k, K, 최대 hop 등 공통값
│   ├── round0.yaml            # SFT 하이퍼파라미터
│   ├── loop.yaml              # ρ_train, 라운드 수, 필터 규칙, 손실 가중치
│   └── ablations/             # A1_joint.yaml, A2_nofilter.yaml ... (base를 덮어쓰는 차이만)
├── data/
│   ├── raw/                   # hotpotqa/, 2wiki/, musique/ 원본
│   ├── corpus/                # wiki-18.jsonl, e5_Flat.index
│   ├── processed/             # 정규화된 jsonl
│   ├── labels/                # gold 청크 매핑, gold 쌍, 상태
│   ├── splits/                # train / calib / eval id 목록 (고정 seed)
│   └── masked/                # 근거 제거 조건용 index 마스크
├── src/c1/
│   ├── io.py                  # jsonl 읽기/쓰기, 공통 스키마(dataclass)
│   ├── retrieval/
│   │   ├── server.py          # FastAPI + FAISS 검색 서버
│   │   └── client.py          # search(query, k, exclude_ids) / batch_search
│   ├── data/
│   │   ├── normalize.py       # 3개 데이터셋 → 공통 스키마
│   │   ├── map_gold.py        # supporting 문단 → wiki-18 청크
│   │   ├── build_pairs.py     # hop별 (b, r) gold 쌍
│   │   ├── relations.py       # 관계 canonical 사전, 군집화
│   │   ├── build_states.py    # teacher-forced / 교란 상태
│   │   └── splits.py
│   ├── candidates/
│   │   ├── relation_cands.py  # R 후보 생성 (q, H만 입력)
│   │   └── target_cands.py    # B 후보 추출 (q, E 원문 구간 + 출처)
│   ├── model/
│   │   ├── prompts.py         # student/teacher 프롬프트, 후보 ID 표기
│   │   ├── scorer.py          # ID 토큰 logit → 분포 (HF / vLLM 공용 인터페이스)
│   │   ├── losses.py          # 집합 CE, KL
│   │   └── calibrate.py       # temperature, threshold
│   ├── loop/
│   │   ├── pipeline.py        # 한 질문의 multi-hop 실행 (검색 고정, 종료 규칙)
│   │   ├── teacher.py         # vLLM teacher 호출, [INSUFFICIENT], 새 b 검증
│   │   ├── cf_filter.py       # 반사실 필터 (§4.2)
│   │   └── rollout.py         # 라운드 rollout 드라이버
│   ├── train/
│   │   ├── dataset.py         # gold 상태 + teacher label 혼합 배치
│   │   └── train.py           # Round 0 SFT / 라운드 갱신 공용
│   └── eval/
│       ├── c1_metrics.py      # 쌍 정확도, Hit@K, 후보 recall, 오류 유형
│       ├── retrieval_metrics.py
│       ├── e2e.py             # EM/F1, LLM-judge
│       ├── calibration.py     # ECE, AUROC/AUPRC
│       ├── baselines.py       # Never/Always/Random/Answer-entropy/Oracle
│       └── stats.py           # bootstrap, McNemar
├── scripts/                   # 아래 단계별 진입점 (번호 = 실행 순서)
│   ├── 00_download.sh
│   ├── 01_start_retriever.sh
│   ├── 02_normalize.py ... 13_report.py
├── tests/                     # 토크나이저 ID, 매핑, 필터 단위 테스트
├── runs/                      # 실험별 출력 (체크포인트, 로그, 예측) — git 제외
└── notebooks/                 # 결과 분석
```

모든 스크립트는 `--config configs/xxx.yaml`과 `--run_dir runs/<이름>`을 받게 합니다. 실험 하나가 `runs/` 아래 폴더 하나라서 비교가 쉽습니다.

## 1.3 환경 설치

conda 환경을 둘로 나눕니다. faiss-gpu와 vLLM의 CUDA·torch 버전이 충돌하는 일이 잦기 때문입니다. (Search-R1도 같은 이유로 검색 환경을 분리합니다.)

```bash
# (1) 검색 서버 환경
conda create -n retriever python=3.10 -y
conda activate retriever
conda install pytorch==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y
conda install -c pytorch -c nvidia faiss-gpu=1.8.0 -y
pip install transformers datasets uvicorn fastapi

# (2) 메인 환경 (student 학습, vLLM, 평가)
conda create -n c1 python=3.10 -y
conda activate c1
pip install vllm            # torch는 vLLM이 맞는 버전으로 설치
pip install transformers accelerate datasets peft deepspeed \
            spacy rapidfuzz rank_bm25 scikit-learn pandas pyyaml \
            wandb httpx tqdm pytest gdown
python -m spacy download en_core_web_sm
```

버전 메모: 위 faiss/torch 버전은 Search-R1 README 기준입니다. 설치 시점에 vLLM이 요구하는 torch 버전을 확인하고 `requirements.lock`으로 고정해 두세요.

## 1.4 [단계 0] 데이터와 index 다운로드 — `scripts/00_download.sh`

```bash
# wiki-18 E5 Flat index와 코퍼스 (Search-R1이 HF에 공개한 것)
python - <<'EOF'
from huggingface_hub import hf_hub_download
for f in ["part_aa", "part_ab"]:
    hf_hub_download("PeterJinGo/wiki-18-e5-index", f, repo_type="dataset", local_dir="data/corpus")
hf_hub_download("PeterJinGo/wiki-18-corpus", "wiki-18.jsonl.gz", repo_type="dataset", local_dir="data/corpus")
EOF
cat data/corpus/part_* > data/corpus/e5_Flat.index && rm data/corpus/part_*
gzip -d data/corpus/wiki-18.jsonl.gz

# HotpotQA (distractor, supporting_facts 포함)
python -c "from datasets import load_dataset; load_dataset('hotpotqa/hotpot_qa','distractor').save_to_disk('data/raw/hotpotqa')"

# 2WikiMultiHopQA: 공식 repo(Alab-NII/2wikimultihop) README의 data_ids.zip(evidences_id 포함) 링크에서 받아 data/raw/2wiki/ 에 압축 해제
#   train/dev에는 evidences(삼중항)가 있고 test에는 없음 → dev를 평가셋으로 사용

# MuSiQue: 공식 repo(StonyBrookNLP/musique)의 download_data.sh (gdown 사용)
#   musique_ans_v1.0_{train,dev}.jsonl 를 data/raw/musique/ 로
```

확인할 것: `wiki-18.jsonl`은 줄마다 `{"id", "contents"}`이고, contents 첫 줄이 문서 제목입니다. 이 제목이 §1.6 매핑의 키가 됩니다.

## 1.5 [단계 1] 검색 서버 — `scripts/01_start_retriever.sh`, `src/c1/retrieval/server.py`

검색을 별도 프로세스(HTTP)로 띄워 두면 student, teacher, 평가 스크립트가 모두 같은 검색기를 씁니다. 설계상 C3를 고정하는 장치이기도 합니다.

```bash
conda activate retriever
CUDA_VISIBLE_DEVICES=0 python -m c1.retrieval.server \
  --index data/corpus/e5_Flat.index --corpus data/corpus/wiki-18.jsonl \
  --model intfloat/e5-base-v2 --port 8000 --fp16
```

서버 API (하나만 있으면 됨)
```
POST /search  {"queries": [str], "topk": 20, "exclude": [[doc_id,...], ...], "mask": "none|<마스크 이름>"}
→ [[{"id", "title", "text", "score"}, ...], ...]
```
- E5 규칙: 질의에 `"query: "` 접두사, 문서는 `"passage: "`로 인코딩된 index입니다.
- `exclude`는 이미 검색한 문서 제외, `mask`는 근거 제거 조건(§3.5) 용입니다. 마스크는 index를 다시 만들지 않고, 검색 결과에서 해당 id를 걸러낸 뒤 top-k를 채우는 방식으로 구현합니다(top-50을 받아 걸러냄).

client 쪽에 **쌍 검색 함수**를 고정 구현합니다. 모든 실험이 이 함수만 씁니다.
```python
def pair_search(pairs, probs, exclude, k=3, topn=20, rrf_c=60):
    """pairs: [(b, r)], probs: 쌍 확률. 질의 = f"{b} {r}". weighted RRF 후 exclude 제외, top-k."""
```

단위 테스트: 질의 `"Berlin country"`의 top-3에 독일 관련 문서가 나오는지, `exclude`가 작동하는지.

## 1.6 [단계 2] 데이터 정규화 — `scripts/02_normalize.py`

세 데이터셋을 공통 스키마로 바꿉니다.
```json
{"qid": "2wiki_xxx", "dataset": "2wiki", "question": "...", "answer": "...", "aliases": [...],
 "type": "compositional|comparison|bridge|...",
 "hops": [ {"hop": 1, "sub_question": "...", "triple": [s, r, o] | null,
            "support_title": "...", "support_text": "...", "answer": "..."} , ... ]}
```
- 2Wiki: `evidences` 삼중항 순서 = hop 순서. comparison 유형은 같은 hop에 삼중항 2개.
- MuSiQue: `question_decomposition`의 각 항목(`question`, `answer`, `paragraph_support_idx`).
- HotpotQA: supporting_facts의 제목 2개. bridge 유형은 질문에 제목이 직접 나오는 쪽을 hop 1로 추정, comparison은 병렬 hop으로 둡니다. 관계 라벨은 비워 둡니다.

```bash
python scripts/02_normalize.py --raw data/raw --out data/processed
```

## 1.7 [단계 3] gold 청크 매핑 — `scripts/03_map_gold.py` (Gate G1)

```bash
python scripts/03_map_gold.py --processed data/processed --corpus data/corpus/wiki-18.jsonl \
  --out data/labels/gold_chunks.jsonl --audit_sample 200 --audit_out data/labels/audit_g1.csv
```
절차
1. 코퍼스의 제목 → 청크 id 목록 사전을 만듭니다(한 번 만들어 pickle로 저장).
2. hop의 `support_title`과 일치하는(대소문자·괄호 정규화, rapidfuzz ≥ 95) 청크 후보를 모읍니다.
3. 후보 중 `support_text`와 토큰 겹침이 가장 큰 청크, 그리고 hop 답 문자열을 포함한 청크를 gold로 지정합니다.
4. 실패 hop이 하나라도 있는 문항은 `mapping_failed=true`로 표시하고 이후 단계에서 제외합니다.
5. `audit_g1.csv`에 200개를 뽑아(문항, hop, 원 문단, 매핑된 청크) **사람이 O/X를 채웁니다**. VS Code에서 CSV를 열어 직접 표시하면 됩니다.

`scripts/03b_audit_score.py`로 O 비율을 계산합니다. **≥ 90%면 G1 통과.**

## 1.8 [단계 4] gold 쌍과 관계 사전 — `scripts/04_build_pairs.py`

```bash
python scripts/04_build_pairs.py --processed data/processed --gold data/labels/gold_chunks.jsonl \
  --relation_llm Qwen/Qwen2.5-7B-Instruct --out data/labels/gold_pairs.jsonl
python scripts/04b_relation_vocab.py --pairs data/labels/gold_pairs.jsonl --n_clusters 200 \
  --out data/labels/relation_vocab.json
```
- 2Wiki: `b = triple[0]`, `r = relation_to_text[triple[1]]`. 관계→자연어 사전(약 30종)은 손으로 한 번 만듭니다. 예: `country → "소속 국가"` 대신 영어 구 `"country"`를 그대로 쓰는 것을 권합니다(E5가 영어 모델).
- MuSiQue: 분해 질문의 `#k`를 이전 hop 답으로 치환한 문장을 7B 모델에 주고 `{"target": 대상 구간, "relation": 관계 구}` JSON을 뽑습니다. target이 질문/이전 답의 원문 구간인지 문자열로 검증하고, 실패하면 버립니다. 200개를 사람이 검수(`audit_pairs.csv`)합니다.
- `relation_vocab.json`: canonical 관계와 군집. 평가에서 r 정답 판정에 씁니다.
- HotpotQA: 쌍 없음. 다음 gold 청크만 기록.

## 1.9 [단계 5] 분할과 상태 생성 — `scripts/05_splits.py`, `scripts/06_build_states.py`

```bash
python scripts/05_splits.py --seed 13 --n_train_2wiki 40000 --n_calib 500 --n_eval 1000 \
  --out data/splits/
python scripts/06_build_states.py --split train --mode teacher_forced,perturbed \
  --out data/labels/states_train.jsonl
python scripts/06_build_states.py --split eval  --mode teacher_forced \
  --out data/labels/states_eval.jsonl
```
상태 스키마
```json
{"sid": "...", "qid": "...", "t": 2, "question": "...",
 "history": [{"b": "...", "r": "...", "b_src": {"doc": "...", "start": 0, "end": 0}, "retrieved": ["docid", ...]}],
 "evidence": [{"id": "...", "title": "...", "text": "..."}],
 "gold_pairs": [["Berlin", "country"]], "next_gold": ["docid", ...], "remaining_gold": [...]}
```
- teacher-forced: 이전 hop의 gold 청크 + 같은 질의로 검색한 나머지 2개 문서를 evidence로 (현실적인 노이즈 포함).
- 교란: evidence의 gold 청크 1개를 같은 제목의 다른 청크나 hard negative로 바꿈.
- 마지막 hop 다음 상태(모든 gold 회수 완료)는 `gold_pairs = [∅]`로 넣어 ∅ 학습에 씁니다.
- 평가 질문의 근거 제거 마스크도 여기서 만듭니다: `data/masked/eval_drop_hop{t}.json`.

## 1.10 [단계 6] 후보 생성 — `src/c1/candidates/` (Gate G2)

**관계 후보** (`relation_cands.py`): 입력은 `question`과 `history`뿐입니다(evidence는 넣지 않음, A9에서만 넣음).
```
프롬프트: "질문과 지금까지 확인한 (대상, 관계)를 보고, 아직 확인하지 않은 관계를 짧은 영어 구로 하나 쓰세요."
student로 temperature 0.8, n=8 샘플 → 소문자·불용어 정규화 → relation_vocab 군집으로 중복 제거 → 최대 5개 + ∅
```
**대상 후보** (`target_cands.py`): `question`과 `evidence`의 원문 구간.
```
spaCy NER(PERSON, GPE, ORG, WORK_OF_ART, DATE 등) + 명사구 → 문서 제목 사전으로 별칭 정규화
→ 출처(doc id, start, end) 부착 → history의 b 재사용 후보 추가 → 등장 빈도·질문 유사도로 최대 12개
```
```bash
python scripts/07_candidate_recall.py --states data/labels/states_eval.jsonl --model Qwen/Qwen2.5-3B-Instruct \
  --out runs/g2_candidates/
```
**G2: gold b와 gold r이 둘 다 후보에 있는 비율 ≥ 85%.** 미달이면 원인을 b 쪽/r 쪽으로 나눠 보고 후보 수나 추출 규칙을 늘립니다.

## 1.11 [단계 7] 점수기 — `src/c1/model/prompts.py`, `scorer.py`

핵심은 **후보를 한 토큰짜리 ID로 표시하고, 다음 토큰 logit을 그 ID들로 제한해 softmax**하는 것입니다. student와 teacher가 같은 함수를 씁니다.

```
[관계 프롬프트]
Question: ...
Resolved so far: (Berlin? no) (A, place of birth) ...
Which relation still needs to be found? Options:
A. country
B. place of death
C. population
D. <none: nothing left to find>
Answer: 
→ 다음 토큰 ∈ {A, B, C, D} 의 logit → softmax → p(r)

[대상 프롬프트]  (상위 3개 r 각각에 대해)
Question: ... / Relation to find: country / Evidence: [1] ... [2] ... [3] ...
Which entity should this relation be applied to? Options:
A. Berlin (evidence [1], "born in Berlin")
B. Paris (evidence [1], "died in Paris")
...
Answer: 
→ p(b | r)
```
- 옵션 글자는 A–L(최대 12개)을 쓰고, `tests/test_tokenizer_ids.py`에서 **Qwen 토크나이저가 "Answer: " 뒤 각 글자를 한 토큰으로 인코딩하는지** 반드시 검사합니다. 공백 포함 여부(`"A"` vs `" A"`) 때문에 가장 자주 틀리는 곳입니다.
- 옵션 순서 편향을 줄이기 위해 학습 시 후보 순서를 무작위로 섞고, 평가 시에는 2가지 순서로 점수를 내 평균합니다(비용이 2배라 A-선택 사항).
- 구현: 학습은 HF `model(**inputs).logits[:, -1, id_tokens]`, rollout·teacher는 vLLM `SamplingParams(max_tokens=1, logprobs=20)` 후 ID 토큰만 골라 재정규화. 상위 20에 없는 ID는 작은 값(예: −30)으로 채웁니다.
- teacher 프롬프트에는 옵션 하나를 더 둡니다: `"X. [INSUFFICIENT] 현재 근거로 판단할 수 없음"`. 새 b 제안이 필요하면 별도 생성 호출로 `{"entity", "doc", "quote"}`를 받고 `quote`가 evidence 원문에 정확히 있는지 검사합니다.

## 1.12 [단계 8] Round 0 SFT — `scripts/08_train.py` + `configs/round0.yaml`

```bash
accelerate launch --num_processes 1 scripts/08_train.py --config configs/round0.yaml \
  --states data/labels/states_train.jsonl --run_dir runs/round0
```
`round0.yaml` 예시
```yaml
model: Qwen/Qwen2.5-3B-Instruct
max_len: 2048
lr: 1.0e-5
epochs: 2
batch_size: 32          # gradient accumulation 포함 유효 배치
bf16: true
gradient_checkpointing: true
loss:
  gold_ce: 1.0          # 집합 CE: -log Σ_{z∈Z*} p(z), r 프롬프트와 b 프롬프트 각각
  teacher_kl: 0.0       # Round 0에서는 0
shuffle_options: true
```
- 한 상태에서 학습 예제가 두 개 나옵니다: 관계 프롬프트 1개, gold r에 대한 대상 프롬프트 1개.
- 손실은 ID 토큰 위 softmax에 대한 CE이므로 일반 SFT 라이브러리(TRL SFTTrainer)보다 `Trainer.compute_loss`를 덮어쓰는 편이 간단합니다.
- 3B 전체 파인튜닝은 A100 80GB 1장에서 gradient checkpointing으로 가능합니다. 메모리가 빠듯하면 LoRA(r=64)로 시작해도 되지만, 이후 비교는 같은 방식으로 통일합니다.

## 1.13 [단계 9] calibration — `scripts/09_calibrate.py` (Gate G3)

```bash
python scripts/09_calibrate.py --ckpt runs/round0/ckpt --calib data/splits/calib --rho 0.3 \
  --out runs/round0/calib.json
```
- calib 셋 상태에서 student logit을 저장 → temperature T를 NLL 최소화(LBFGS)로 맞춤
- 보정된 쌍 분포에서 \(u_t = 1-\max p\) (A6에서 entropy, margin 추가)
- `calib.json`에 `T`, `tau@{0.05,0.1,0.2,0.3,0.4}`(호출률별 threshold), ECE, `AUROC(u_t → 쌍 오류)` 저장
- **G3: AUROC ≥ 0.70.**

## 1.14 [단계 10–12] 라운드 loop — `scripts/10_rollout.py`, `11_filter.py`, `08_train.py`

teacher 서버를 먼저 띄웁니다.
```bash
conda activate c1
CUDA_VISIBLE_DEVICES=4,5,6,7 vllm serve Qwen/Qwen2.5-72B-Instruct \
  --tensor-parallel-size 4 --enable-prefix-caching --max-model-len 8192 --port 8100
# 개발 단계: Qwen/Qwen2.5-32B-Instruct, --tensor-parallel-size 2
```

라운드 k 실행
```bash
K=1
python scripts/10_rollout.py --ckpt runs/round$((K-1))/ckpt --calib runs/round$((K-1))/calib.json \
  --questions data/splits/rollout_round$K.txt --rho 0.3 --teacher http://localhost:8100 \
  --retriever http://localhost:8000 --max_hops 4 --K 2 --k 3 --out runs/loop/round$K/rollout.jsonl

python scripts/11_filter.py --rollout runs/loop/round$K/rollout.jsonl --retriever http://localhost:8000 \
  --out runs/loop/round$K/teacher_labels.jsonl --e2e_verify_n 2000

python scripts/08_train.py --config configs/loop.yaml --init runs/round$((K-1))/ckpt \
  --states data/labels/states_train.jsonl --teacher_labels "runs/loop/round[1-$K]/teacher_labels.jsonl" \
  --run_dir runs/round$K

python scripts/09_calibrate.py --ckpt runs/round$K/ckpt --calib data/splits/calib --rho 0.3 \
  --out runs/round$K/calib.json
```
`scripts/run_loop.sh`로 K=1..4를 감싸고, 각 단계가 끝나면 `runs/loop/round$K/DONE_<단계>` 파일을 만들어 중간에 끊겨도 이어서 돌 수 있게 합니다.

**rollout 한 질문의 흐름** (`pipeline.py`)
```
H = [], E = [], retrieved = set()
for t in 1..4:
    R = relation_cands(q, H);  B = target_cands(q, E, H)
    p = student.score(q, H, E, R, B) / T     # 보정 적용
    if p(∅) > 0.5: break                     # 종료 규칙 (C2 최소화)
    u = 1 - max p(b, r)
    if u > τ:  (학습 rollout 또는 평가에서 예산 ρ일 때)
        pT = teacher.score(같은 R, B + [INSUFFICIENT])
        기록: state, p, pT, 후보, 새 b 제안
        pairs = top_K(pT)   # 평가: 그대로 따름 / 학습: 필터 결과가 나오기 전이므로 teacher를 따르고 기록만
    else:
        pairs = top_K(p)
    E = pair_search(pairs, exclude=retrieved);  retrieved |= ids(E);  H.append(...)
answer = reader(q, 모든 E)
```
- 학습 rollout에서 다음 hop을 teacher 쪽으로 진행할지 student 쪽으로 진행할지는 설계 §4.4대로 "채택된 경우 teacher"입니다. 필터는 검색만 하므로 `pipeline.py` 안에서 바로 계산해도 됩니다(`11_filter.py`를 rollout 안에서 함수로 호출). 별도 스크립트는 재계산·검증용으로 남깁니다.

**필터** (`cf_filter.py`)
```python
def classify(state, p_student, p_teacher, search):
    S = search(top_K(p_student), exclude=state.retrieved, k=20)
    T = search(top_K(p_teacher), exclude=state.retrieved, k=20)
    rrS, rrT = rr(S, state.next_gold), rr(T, state.next_gold)       # top-20 밖이면 0
    hitS, hitT = hit_at(S, state.next_gold, 3), hit_at(T, state.next_gold, 3)
    if rrT > rrS and hitT:                                    return "corrected", 1.0
    if argmax(p_student) == argmax(p_teacher) and hitS and hitT: return "confirmed", 0.5
    if rrT < rrS:                                             return "teacher_worse", 0.0
    if not hitS and not hitT and p_teacher["INSUFFICIENT"] > .5: return "insufficient", 0.0  # C2용 저장
    return "invalid", 0.0
```
teacher label의 `[INSUFFICIENT]` 확률은 KL 계산 전에 제거하고 나머지를 재정규화합니다.

**갱신** (`configs/loop.yaml`)
```yaml
init_from: previous      # A8: base
epochs: 1
loss: {gold_ce: 1.0, teacher_kl: 1.0, kl_temperature: 2.0}
mix: {gold_ratio: 0.5}   # 배치의 절반은 gold 재표집
teacher_label_weight: {corrected: 1.0, confirmed: 0.5}
rho_train: 0.3
rounds: 4
```

## 1.15 [단계 13] 평가 — `scripts/12_eval.py`, `13_report.py`

```bash
# C1 고유 지표 (teacher-forced, 호출 없음)
python scripts/12_eval.py --mode c1 --ckpt runs/round$K/ckpt --states data/labels/states_eval.jsonl \
  --out runs/eval/round$K/c1.json

# end-to-end (예산 ρ별, 정책별)
for POLICY in pair_unc random answer_entropy never always oracle_pair oracle_call; do
  for RHO in 0.05 0.1 0.2 0.4; do
    python scripts/12_eval.py --mode e2e --policy $POLICY --rho $RHO --ckpt runs/round$K/ckpt \
      --calib runs/round$K/calib.json --eval_ids data/splits/eval --reader Qwen/Qwen2.5-7B-Instruct \
      --judge <teacher와 다른 계열 모델> --out runs/eval/round$K/${POLICY}_${RHO}.json
  done
done

# 근거 제거 조건 (∅ 조기 종료, 근거 없이 답하는 비율)
python scripts/12_eval.py --mode e2e --policy pair_unc --rho 0.2 --mask eval_drop_hop2 ...

# 표와 그림, bootstrap CI
python scripts/13_report.py --eval_dir runs/eval --out runs/report/
```
- `never`, `always`, `oracle_*`는 ρ와 무관하므로 한 번만 돌리도록 스크립트에서 건너뜁니다.
- `random`과 `answer_entropy`는 **실제 호출률이 pair_unc와 같아지도록** 각 정책의 threshold를 calib 셋에서 따로 맞춥니다.
- reader와 judge는 vLLM 서버로 띄우고, 예측 파일(`*.pred.jsonl`)을 남겨 judge만 다시 돌릴 수 있게 합니다.

`.vscode/launch.json` 예시
```json
{
  "version": "0.2.0",
  "configurations": [
    {"name": "rollout (20문항 디버그)", "type": "debugpy", "request": "launch",
     "program": "${workspaceFolder}/scripts/10_rollout.py",
     "args": ["--ckpt","runs/round0/ckpt","--calib","runs/round0/calib.json",
              "--questions","data/splits/rollout_round1.txt","--limit","20",
              "--rho","0.3","--teacher","http://localhost:8100","--retriever","http://localhost:8000",
              "--out","runs/debug/rollout.jsonl"],
     "console": "integratedTerminal", "justMyCode": false}
  ]
}
```

## 1.16 로그와 재현성
- 모든 run 폴더에 `config.resolved.yaml`, git commit hash, seed, 데이터 split 해시를 저장
- wandb 프로젝트 하나에 `round`, `policy`, `rho`, `ablation` 태그
- teacher 응답은 `(state 해시, 후보 해시, 모델명)` 키로 디스크 캐시. ablation과 재실행에서 teacher 비용을 크게 줄여 줍니다.

---

# 2부. 실험 진행 순서

각 실험은 앞 gate를 통과해야 다음으로 갑니다. 괄호 안은 대략적인 A100 GPU-시간입니다(설계 §8 추정 기준).

## Phase A. 기반 점검 (1주차)

**E0. 파이프라인 연기(smoke) 테스트** (< 1)
- 각 데이터셋 20문항으로 단계 2–7과 rollout 1회를 끝까지 돌립니다. teacher는 7B로 대체.
- 통과 기준: 오류 없이 끝나고, `pytest tests/`(토크나이저 ID, 매핑, 필터) 모두 통과.

**E1. 라벨 품질 (Gate G1)** (CPU 위주)
- 매핑 200개, MuSiQue 쌍 200개 사람 검수.
- **G1: 매핑 정밀도 ≥ 90%, MuSiQue 쌍 정밀도 ≥ 85%.** 미달이면 매핑 규칙을 고치고 다시 검수.

**E2. 후보 recall (Gate G2)** (약 1)
- eval 상태에서 gold b, gold r이 후보에 있는 비율.
- **G2: ≥ 85%.** 미달이면 이후 모든 수치의 상한이 낮아지므로 여기서 해결합니다.

**E3. 검색 상한 점검 (C3 oracle, 프로젝트의 ③ 실험과 공유)** (약 2)
- teacher-forced eval 상태에서 질의 4종 비교: Main 질문만 / b만 / r만 / gold `"b r"` 결합. 지표는 next-gold Recall@3, MRR.
- **판단:** gold 결합이 Main만보다 Recall@3을 분명히 올려야 "C1을 잘하면 검색이 좋아진다"는 전제가 섭니다. 차이가 작다면 C1 loop를 돌려도 검색 지표로는 효과가 안 보일 수 있으니, 이 결과를 보고 진행 여부를 다시 논의하세요.

## Phase B. Student 기준선 (2주차)

**E4. Round 0 SFT** (약 18)
- 결과: `runs/round0`. C1 지표(쌍 정확도, Hit@2, 오류 유형) 기록.

**E5. 불확실성 점검 (Gate G3)** (약 1)
- calib 셋에서 ECE, \(u_t\)의 쌍 오류 AUROC. 1−max p / entropy / margin 세 가지 모두 계산(A6 미리보기).
- **G3: 가장 좋은 점수의 AUROC ≥ 0.70.** 미달이면 loop 전에 deferral head(작은 MLP로 쌍 오류 예측)를 먼저 학습합니다.

**E6. Teacher 파일럿 (Gate G4)** (약 2)
- 32B teacher로 calib 셋에서 \(u_t\) 상위 1,000개 상태 호출 → 필터 분류 비율.
- **G4: corrected + confirmed ≥ 30%.** 미달이면 teacher 프롬프트, 후보 표기, 72B 전환 순으로 손봅니다.
- 같은 1,000개에서 "필터 통과"와 "gold 쌍 일치"의 일치율도 기록합니다(필터 신뢰도).

## Phase C. 학습 loop (3–4주차)

**E7. 메인 loop, Round 1–4** (약 54)
- ρ_train = 0.3, 72B teacher, 기본 설정.
- 라운드마다 바로 평가: C1 지표 + end-to-end `pair_unc`(ρ = 0.05/0.1/0.2/0.4) + 호출 0 + 고정 τ₀ 호출률.
- 중간 점검: Round 2에서 고정 예산 성능이 Round 0보다 나아지지 않으면 Round 3–4 전에 필터 통과 label 수와 구성비를 확인합니다.
- 성공 기준: 고정 예산에서 Round 4의 next-gold Recall@3이 Round 0보다 bootstrap CI 밖으로 높음 (H4).

**E8. 최종 정답 반사실 검증** (라운드당 약 1.5, E7에 포함)
- 라운드마다 2,000 상태에서 "teacher 따라 끝까지" vs "student 따라 끝까지" 정답 비교 → 순위 필터와 최종 정답 개선의 일치율.

## Phase D. 비교와 분석 (5주차)

**E9. 호출 정책 baseline** (약 40)
- 최종 체크포인트와 Round 0 체크포인트 각각에서 Never / Always / Random@ρ / Answer-entropy@ρ / Pair-uncertainty@ρ / Oracle pair / Oracle call.
- 성공 기준 (H2): ρ=20%에서 Pair-uncertainty가 Random과 Answer-entropy를 EM과 next-gold Recall 모두에서 이김 (paired bootstrap p<0.05).

**E10. 증류 대조군** (약 100)
- Gold-only 연장 학습 / Self-training / Unfiltered distill / Teacher on random states.
- teacher 캐시를 재사용하므로 teacher 비용은 적고 학습 비용이 대부분입니다.
- 성공 기준 (H3): 기본 loop가 네 대조군 모두보다 호출 0 조건의 쌍 정확도와 next-gold Recall이 높음.

**E11. 필수 ablation: A1, A2, A3, A5, A6** (약 150)
- 각각 R=2 라운드까지만 돌려 경향을 보고, 효과가 큰 2개만 R=4까지 연장.
- A1(분해 순서)은 후보·프롬프트가 바뀌므로 Round 0부터 다시 학습합니다.

**E12. 근거 제거 조건과 hop별 분석** (약 10)
- 마스크 index에서 ∅ 조기 종료율, 근거 없이 답한 비율.
- MuSiQue 2/3/4-hop별, 2Wiki 유형별 성능과 호출률.

## Phase E. 선택 실험과 마무리 (6주차)

**E13. 선택 ablation: A4, A7, A8, A9, A10, A11, A12** — 시간이 남는 만큼
**E14. 외부 비교** — Search-R1(3B), ExecutionRAG를 같은 E5/wiki-18/top-3에서 1회
**E15. 보고서** — 설계 §6.6의 그림 5종, 오류 사례 20개, 모든 수치에 95% CI

## 실행 순서 요약표

| 순서 | 실험 | 산출물 | 다음으로 가는 조건 |
|---|---|---|---|
| 1 | E0 smoke | 로그 | 테스트 통과 |
| 2 | E1 라벨 품질 | audit csv | **G1** |
| 3 | E2 후보 recall | runs/g2_candidates | **G2** |
| 4 | E3 검색 상한 | runs/e3_oracle_query | gold 결합 > Main 질의 |
| 5 | E4 Round 0 | runs/round0 | — |
| 6 | E5 불확실성 | calib.json | **G3** |
| 7 | E6 teacher 파일럿 | pilot_labels.jsonl | **G4** |
| 8 | E7(+E8) 메인 loop | runs/round1..4 | H4 |
| 9 | E9 호출 baseline | runs/eval/* | H2 |
| 10 | E10 증류 대조군 | runs/ctrl_* | H3 |
| 11 | E11 필수 ablation | runs/abl_* | — |
| 12 | E12 근거 제거, hop별 | runs/eval/mask_* | — |
| 13 | E13–E15 | report/ | — |

## 처음 일주일에 만들 코드 우선순위

1. `retrieval/server.py`, `client.py`의 `pair_search` (모든 것이 여기에 의존)
2. `data/normalize.py`, `map_gold.py` + 검수 CSV 출력
3. `model/prompts.py`, `scorer.py` + `tests/test_tokenizer_ids.py`
4. `candidates/` 두 파일 + `07_candidate_recall.py`
5. `loop/pipeline.py` (teacher 없이 student만으로 먼저 끝까지 돌게)
6. 그다음 `train.py`, `calibrate.py`, `teacher.py`, `cf_filter.py`

5번까지 되면 E0–E3를 모두 돌릴 수 있고, 학습 코드 없이도 첫 번째 go/no-go 판단(E3)을 내릴 수 있습니다.
