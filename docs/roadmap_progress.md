# 진행 현황 (기획서 부록 B 9–12주차 따라잡기)

기획서 일정은 바꾸지 않고 단계 순서대로 진행한다. 완료 조건·증빙은 부록 B 그대로다.

| 단계 | 기획서 주차 | 할 일 | 상태 | 증빙 |
|---|---|---|---|---|
| 1 | 9주차 | 저장소·환경 준비 | 완료 (PR #1) | requirements.txt, decision_log |
| 2 | 9주차 | 유형 정의서 v0.1 | 완료 (PR #2) | docs/type_definition_v0.1.md |
| 3 | 9주차 | 패치 날짜 확인, 묶음 후보 | 완료 (PR #3) | data/manifest/patch_candidates.md |
| 4 | 9주차 | 주·보조 게임 비추천 수집·정제, 작성자 정보 제거, 묶음 A·B 확정 | 완료 (PR #5) | data_manifest.json, pii_check.log |
| 5 | 10주차 | 개발셋 50건·시험셋 200건 추출 (ID 분리, 중복 0) | 완료 (PR #6) | data/splits/split_summary.json |
| 6 | 10주차 | 개발셋 50건 라벨 + 직접 분류 시간 측정 | 완료 (PR #7) | labels/dev_v1_labels.csv, labels/timing_log.csv |
| 7 | 10주차 | 시험셋 200건 라벨 | 완료 (PR #8) | labels/eval_v1_labels.csv, eval_v1_labels_recheck_log.csv |
| 8 | 10주차 | 기준선 A(키워드)·B(BERTopic) | 완료 (PR #9) | docs/baseline_report.md |
| 9 | 11주차 | 분류 프롬프트·모델 선택(개발셋), 신뢰도 기준 | 완료 (PR #10) | docs/llm_dev_report.md, config/llm_v1.json |
| 10 | 11주차 | 주 게임 배치 + trace, 비용 첫 측정, 30건 기준 고정 | 완료 (PR #11) | docs/batch_report_v1.md, docs/cost_report.md, docs/injection_report.md, config/aggregation_v1.json |
| 11 | 11주차 | 개발셋 재라벨(6단계 7일 뒤, 12.03 이후) → κ | 완료 (PR #12) | docs/relabel_report.md, docs/type_definition_v0.2.md |
| 12 | 12주차 | 이중 집계·순위 안정성 | 완료 (PR #13) | docs/aggregation_report.md, data/agg/agg_v1.json |
| 13 | 12주차 | 인용 요약·검증 | 완료 (PR #14) | docs/summary_report.md, labels/citation_check_v1.csv |
| 14 | 12주차 | 평가 자동화 → 시험셋 1회 → H1 판정 | 완료 (PR #15) | docs/eval_report_v1.md |
| 14-1 | 12주차 | **A/B 실험: 오프라인 비교 + 온라인 설계·배정 시뮬레이션** (추가) | 완료 (PR #16) | docs/ab_offline_v1.md, src/reviewtrace/ab_assign.py |
| 13w-1 | 13주차 | 화면 집계를 키워드 A + 사람 검토로 전환 (14단계 결정 반영) | 완료 (PR #17) | docs/aggregation_v2_report.md, data/agg/agg_v2.json, config/aggregation_v2.json |
| 13w-2 | 13주차 | 핵심 3화면 + 최소 API + 인수 테스트 AT-01~07 | 완료 (PR #18) | docs/screens_v1.md, logs/at_results.log, src/reviewtrace/app.py |
| 13w-3 | 13–14주차 | 위험·통제·증거 표, 운영 계획 한 장, README 실행 방법 | 완료 (PR #19) | docs/risk_controls.md, docs/ops_plan_v1.md, README.md |
| 14w-1 | 14주차 | 프롬프트 v3(정의서 v0.2) 새 확인셋 100건 검증 (추가) | 완료 (PR #21) — 보류 유지 | docs/prompt_v3_plan.md, docs/prompt_v3_report.md, data/eval/holdout_v2.json |

묶음 A·B(4단계 확정): A=2025-10-14 패치 후 24일(영어·한국어 비추천 568건), B=2025-11-07 패치 후 30일(456건), 차이 19.7%.
직접 분류 시간(6단계): 개발셋 50건 합계 1,204초, 리뷰당 평균 24.1초.
기준선(8단계, 시험셋 1회): A 키워드 macro-F1 0.382, B BERTopic 0.309 → 14단계 LLM 목표 0.75 이상 및 0.409 이상, 중단 기준 0.359 미만.
LLM 선택(9단계, 개발셋): qwen2.5:7b-instruct(로컬 Ollama) + cls-v2 + 확신 기준 0.5. 개발셋 macro-F1 0.456, 검토 대기 40%(B3 20% 미달), API 비용 0원.
주 게임 배치(10단계): 10,993건 6.65시간, 형식 통과 99.3%, 검토 대기 40.3%, 1천 건당 GPU 전기 약 19원(API 0원). 표본 부족 기준 30건 고정. R09 스키마 외 출력 0/20, 지시 따름 7/20.
재라벨(11단계): 개발셋 κ 0.69, T03·T06·T07·T08 기준 0.6 미만 → 정의서 v0.2. 시험셋 정답은 82건 보완 뒤 14단계 전에 확정.
이중 집계(12단계): 묶음 A·B 모두 순위 확정(A: T03·T07·T06, B: T03·T06·T07). 개발셋 기준 T06·T07 과다·T08 과소 예측이라 모델 편향 가능성을 함께 표시.
인용 요약(13단계): 14개 요약, 자동 검증 제거율 19.1%, 사람 충실도 28/34(82.4%)로 목표 95% 미달 → 화면 ②는 근거 리뷰 목록을 기본으로.
H1 판정(14단계): LLM 0.354 · A 0.380 · B 0.321, 중단선 0.371 미달 → '기준선 + 사람 검토' 구조로 전환(화면 집계는 키워드 A, 모두 잠정 표시).
A/B 오프라인(14-1단계): LLM 기반 화면 A·B 모두 두 묶음 상위 3 틀림(배지도 '확정') → 온라인 실험 버전을 전환 구조(키워드 잠정 vs 사람 확정 + 배지)로 갱신. 버전당 388계정 필요.
집계 전환(13주차-1): 화면 라벨을 키워드 A로 바꾸고 10,993건 모두 잠정(검토대기). 확정 기준은 사람 검토만(시험셋 200건: 사람확정 71·사람수정 129). 키워드 빈 라벨 3,392건(31%). 세 기간 모두 순위 미확정(사람 검토 T03만 30건 이상).
화면·API(13주차-2): FastAPI(/health·422·요청 ID) + 화면 ①②③ + 새 리뷰 넣어 보기. 실제 데이터 AT-01~07 7/7 통과(AT-03은 복사본 흉내, AT-04는 장애 주입). 보조 게임 773건 키워드 배치로 표본 부족 상태 확인.
위험·운영(13주차-3): 위험 12개를 통제 위치·증거와 한 행씩 연결. 운영 계획에 고정 버전·배포 조건, 비용(모델 0원·사람 검토 1천 건당 3.6–6.7시간), 지연(LLM 호출 p95 4.4초, 분모 11,074), 정상·피크·실패 대응, 공개 보류와 철회 조건.
프롬프트 v3(14주차): 새 확인셋 100건에서 키워드 0.494 · LLM v1 0.350 · LLM v3 0.411. 미리 정한 기준으로 보류 유지. v1−A 구간이 0을 포함하지 않아 전환 결정이 새 데이터에서도 지지됨.
오류 분해(14주차-2): 잃은 점수의 92–97%가 T03 밖 작은 유형. 오탐은 대부분 난이도 불만 리뷰에 다른 유형을 덧붙인 것이고, T08은 키워드 과다·LLM 누락으로 반대. 사람 자기 일치도 해석 기준은 재라벨 전에 고정(12.16 재라벨).
