# ReviewTrace

Steam 비추천 리뷰 근거 기반 불만 분석 (LLMOps 2026-2 기말 프로젝트, 장민수)

게임 운영자가 비추천 리뷰에서 불만 유형 순위를 근거 리뷰와 함께 확인하도록 돕는다. 시험셋 200건 비교에서 LLM 자동 분류(macro-F1 0.354)가 키워드 기준선(0.380)보다 낮아, **라벨은 키워드 기준선(사람 검토 전 잠정), 순위는 사람이 확인한 리뷰로만** 정하고 LLM 은 참고 라벨과 근거 구절만 보여 준다.

| 보고서 | 내용 |
|---|---|
| `docs/eval_report_v1.md`, `docs/eval_decision_v1.md` | 시험셋 비교와 운영 결정 |
| `docs/screens_v1.md`, `logs/at_results.log` | 화면·API, 인수 테스트 AT-01~07 |
| `docs/risk_controls.md` | 위험·통제·증거 표 |
| `docs/ops_plan_v1.md` | 운영 계획 한 장(비용·지연·용량·복구) |
| `docs/prompt_v3_plan.md`, `docs/prompt_v3_report.md` | 정의서 v0.2 프롬프트 실험(새 확인셋 100건, 기준 사전 고정) |
| `docs/regression_v1_report.md` | 실패 사례 회귀셋 30건(설정을 바꿀 때마다 같은 사례로 점검) |
| `docs/error_breakdown_v1.md` | 오류 분해: 점수를 어디서 잃었나(유형별 오탐·누락, 본문 없이 라벨·예측만) |
| `docs/self_agreement_v2_plan.md`, `docs/self_agreement_v2_report.md` | 사람 자기 일치도(확인셋 재라벨, 해석 기준 사전 고정) → 0.610, 목표 재설정 |
| `docs/decision_log.md` | 단계별 결정 기록 |

- 기획서: LLMOps_ReviewTrace_기획서_장민수_v0.2 (부록 B 로드맵 9–16주차)
- 원문 리뷰·API 키·.env는 저장소에 올리지 않는다 (기획서 A8).

## 폴더

| 폴더 | 내용 | 저장소 |
|---|---|---|
| `config/` | 대상 게임·언어·T1 기간 규칙 | 올림 |
| `data/raw/`, `data/clean/` | 수집 원문, 정제 데이터 | **올리지 않음** |
| `data/manifest/` | data_manifest.json (건수·기간 기록) | 올림 |
| `labels/` | 리뷰 ID와 정답 라벨만 | 올림 |
| `docs/` | 유형 정의서, 결정 기록(E5 이어 쓰기) | 올림 |
| `logs/` | pii_check.log, trace 요약 | 올림 |
| `src/reviewtrace/` | 수집·정제·분류·집계 코드 | 올림 |

## 환경 (Windows)

```powershell
& "$HOME\miniconda3\Scripts\conda.exe" create -n reviewtrace -c conda-forge --override-channels python=3.11 -y
& "$HOME\miniconda3\envs\reviewtrace\python.exe" -m pip install -r requirements.txt
```

맥에서는 `conda create -n reviewtrace -c conda-forge python=3.11` 후 같은 requirements를 설치한다.

## 실행 (Windows PowerShell, 원문이 있는 PC 에서)

```powershell
cd $HOME\Documents\reviewtrace
$py = "$HOME\miniconda3\envs\reviewtrace\python.exe"
& $py -m pytest -q                       # 테스트 (원문 없이도 돈다)
& $py scripts\w13_keyword_switch.py      # 주 게임 키워드 잠정 라벨 + 시험셋 사람 검토 이력 → 집계
& $py scripts\w13_batch.py               # 보조 게임 키워드 배치 (--fail-at N 은 장애 주입 시험)
& $py scripts\w13_at_check.py            # 인수 테스트 AT-01~07 → logs/at_results.log
& $py scripts\serve.py                   # 화면 http://127.0.0.1:8000 (Ollama 가 꺼져 있으면 --no-llm)
```

- LLM 참고 라벨은 로컬 Ollama `qwen2.5:7b-instruct`, trace 는 로컬 Langfuse(localhost:3011)에만 보낸다. 키는 `.env` 에 직접 넣는다(`.env.example` 참고).
- 버전 확인: `GET http://127.0.0.1:8000/health` 의 `versions`.

