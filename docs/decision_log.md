# 검증·결정 기록 (기획서 부록 E5 이어 쓰기)

| 날짜 | 단계 | 목표 | 입력·제약 | AI 산출물 | 사람 수정·테스트 | 채택·기각과 이유 | 다음 행동 |
|---|---|---|---|---|---|---|---|
| 11.20 | 1단계 | 저장소·환경 준비 | Windows PC, 비공개 저장소, 원문·키 제외(A8) | 폴더 구조·.gitignore·requirements·설정 파일 (Claude) | PC 도구 점검(env_check): git·Python PATH 없음, Miniconda 3.13·RTX 4060 Ti 8GB·LM Studio 있음 | 채택 — Miniconda로 전용 환경 reviewtrace(Python 3.11.18, conda-forge) 생성·패키지 설치 확인(setup_log: OK) | 2단계 유형 정의서 v0.1 |
