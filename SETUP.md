# Semi_Hop 실행 준비

이 저장소에는 코드와 작은 라벨만 들어 있습니다. 코퍼스, 임베딩, 학습된 3B adapter, 실행 결과(`runs/`), LLM 캐시는 용량 때문에 빠져 있습니다. 아래 순서대로 다시 만들어야 합니다.

## 1. 환경
- Python 3.12, CUDA GPU (8GB에서 실행 확인)
- `pip install -r requirements.txt` (torch는 CUDA 빌드로 설치)
- [Ollama](https://ollama.com) 설치 후 `ollama pull qwen2.5:14b-instruct`, `ollama pull qwen2.5:3b-instruct`
- 실행 위치는 저장소 루트이고, 명령은 `python -X utf8 -W ignore scripts/...` 형태입니다.

## 2. 원본 데이터 (`data/raw/`)
| 경로 | 출처 |
|---|---|
| `data/raw/musique/musique_ans_v1.0_train.jsonl`, `..._dev.jsonl` | MuSiQue (Answerable v1.0) |
| `data/raw/2wiki/train.json`, `dev.json` | 2WikiMultihopQA |
| `data/raw/hotpotqa/hotpot_dev_distractor_v1.json` | HotpotQA |

## 3. 데이터 만들기
`data/splits/`, `data/labels/gold_*.jsonl`, `data/labels/relation_vocab.json`, `data/fill_train/`은 저장소에 들어 있습니다.
```
python -X utf8 scripts/02_normalize.py            # -> data/processed/ (저장된 splits 사용)
python -X utf8 scripts/01b_build_pooled_corpus.py  # -> data/corpus/pooled.jsonl, pooled_e5.npy (E5-base-v2)
```
E5 모델은 로컬에 없으면 HuggingFace(`intfloat/e5-base-v2`)에서 받습니다.

## 4. 3B filler 학습과 Ollama 등록
```
python -X utf8 scripts/j2_train_filler.py                # QLoRA -> runs/j2_filler_3b/adapter
python -X utf8 scripts/j3_export_ollama.py <병합 저장 경로> c1-filler-3b
```
`j3_export_ollama.py`의 기본 저장 경로는 `D:/c1_models/...`이므로 첫 번째 인자로 경로를 지정하세요. 본 실험은 Q8 양자화 모델(`c1-filler-3b-q8`)을 사용했습니다.

## 5. 메인 실험 (최고 설정: 1,016문항 47.9%)
```
python -X utf8 -W ignore scripts/e2g_end_to_end.py --big --plan_format slot --reason_slots --ev_window \
  --filler c1-filler-3b-q8 --out runs/fix1_reason_win
```
- 캐시(`--cache`, `--plan_cache`)는 빠져 있어서 처음 실행에서는 LLM을 모두 새로 호출합니다. RTX 2070 Super 기준 문항당 약 10초 이상 걸립니다.
- 오라클 진단 실험: 위 명령에 `--feedback oracle_diag --verify_budget 3`를 추가합니다.
- 실험별 결과와 해석은 `README.md`에 있습니다.

## 참고
- wiki-18 관련 스크립트(`00_*`, `03w_*`, `c1/retrieval/wiki18.py`)는 기본 경로가 `D:/c1_wiki18`입니다. 메인 실험은 pooled 코퍼스만 사용합니다.
