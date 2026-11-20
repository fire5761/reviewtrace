# ReviewTrace

Steam 비추천 리뷰 근거 기반 불만 분석 (LLMOps 2026-2 기말 프로젝트, 장민수)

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
