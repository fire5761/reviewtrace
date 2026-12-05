# 유형별 인용 요약·검증 (13단계)

- 실행 s13-20261204T213441Z · qwen2.5:7b-instruct (9단계 고정 모델) · 프롬프트 sum-v1 (sha256 d394d11d4697)
- 근거 리뷰: 범위·유형의 확정 기준 리뷰를 paraphrase-multilingual-MiniLM-L12-v2 임베딩으로 10묶음(k-평균, 시드 20261205)으로 나눠 묶음마다 중심에 가장 가까운 1건
- 인용 검증(자동): 인용 없음·없는 리뷰 ID·원문에 없는 구절·8자 미만 구절이면 문장을 지운다. 다시 생성하지 않는다.
- 걸린 시간 5.0분 · 토큰 입력 20,731 / 출력 8,619 · API 비용 0원(로컬)

## 1. 자동 인용 검증

| 지표 | 값 |
|---|---|
| 요약 수 | 14 (형식 실패 0) |
| 생성 문장 | 42 |
| 지운 문장 (자동 검증 제거율) | 8 (19.1%) |
| 화면에 보일 문장 | 34 |

지운 사유: quote_not_verbatim 8

사람 충실도 검사(R03 목표: 화면에 보일 문장 50개 중 48개 이상)는 `scripts/citation_check_tool.py`로 따로 하고, 결과는 14단계 평가 리포트에 넣는다.

## 3. 사람 충실도 검사 (R03)

화면에 보일 문장 34개 전체를 직접 검사했다(계획은 50개였으나 자동 검증 뒤 남은 문장이 34개). 기준: 문장의 내용이 인용한 리뷰에 실제로 있으면 충실, 과장·일반화·리뷰에 없는 내용·유형과 맞지 않는 내용이 하나라도 있으면 불충실.

| 지표 | 값 |
|---|---|
| 충실 | 28 / 34 (**82.4%**) |
| 목표 (95% 이상) | **미달** |
| 3초 안에 판정한 문장 | 7개 (모두 충실) |
| 그 7개를 뺀 충실도 | 21 / 27 (77.8%) |

| 불충실 문장 | 유형 | 메모 |
|---|---|---|
| ALL-T04-2 | T04 | 과금방식이라는 말이 왜 들어가는지 모르겠음 |
| A-T06-3 | T06 | UI가 어렵다는 말은 없음 |
| A-T06-2 | T06 | 조작, UI에 대한 언급이 없음 |
| ALL-T02-3 | T02 | 버그에 관한 내용은 언급없음 |
| ALL-T08-1 | T08 | 인용구절 이외의 문장에는 스토리가 들어가지만, 인용구절에는 스토리 언급이 없음 |
| ALL-T02-1 | T02 | 디자인에 관련된 언급은 없음 |

3초 안에 판정한 7개는 다시 읽지 못했을 수 있어, 실제 충실도는 위 값보다 낮을 수 있다. 불충실 문장은 대부분 요약이 해당 유형에 맞추려고 리뷰에 없는 성격(UI·버그·과금·디자인)을 붙인 경우다. 자동 인용 검증은 구절이 원문에 있는지만 보므로 이런 문장을 걸러 내지 못한다.

## 2. 범위·유형별 요약

원문 구절은 저장소에 올리지 않는다(A8). 문장 끝 괄호는 근거 리뷰 ID다.

### 묶음 A (2025-10-14–2025-11-06) · T03 밸런스·난이도 (확정 n=244, 1위)

- 게임의 난이도가 과도하게 높아 플레이어에게 스트레스를 주고 있습니다. "1분간의 보스 뒤돌음은 지구상에서 가장 멍청한 것"이라고 일부 리뷰에서는 비판합니다. (207609914, 208150090)
- 특히 보스 뒤돌음은 플레이어에게 많은 시간을 낭비시킵니다. "보스 뒤돌음은 지루하고 시간 소비적"이라는 의견이 있습니다. (207609914)
- 게임의 난이도는 플랫폼 기술을 요구하며, 이는 특히 시간이 부족한 플레이어에게 과도합니다. "컨트롤 능숙하고 체력과 집중력이 좋은 젊은 친구들은 할 수 있을지도 모르겠지만, 나는 할 수 없다"는 의견이 있습니다. (207950798)

### 묶음 A (2025-10-14–2025-11-06) · T07 콘텐츠 부족 (확정 n=130, 2위)

- *인용 검증 실패로 지운 문장 3개*

### 묶음 A (2025-10-14–2025-11-06) · T06 UI·조작 (확정 n=82, 3위)

- 게임의 조작과 UI가 일부 사용자들에게 매우 어렵게 느껴진다는 불만이 있습니다. "컨트롤 능숙하고 체력과 집중력이 좋은 젊은 친구들은 박치기해가며 어떻게든 할 수 있을지도 모르겠음. 나는 아님." (review_id=207950798) (207950798)
- 게임의 조작과 UI가 너무 어렵고 스트레스를 주는 것으로 평가받습니다. "Devs have zero respect for our time and nerves." (review_id=208412121) (208412121)
- 게임의 조작과 UI가 너무 어렵고 스트레스를 주는 것으로 평가받습니다. "Devs have zero respect for our time and nerves." (review_id=206754531) (206754531)

### 묶음 A (2025-10-14–2025-11-06) · T02 버그·크래시 (확정 n=32, 4위)

- 또한, 게임 내에서 발생하는 크래시와 불안정한 게임 플레이에 대한 불만도 제기되었습니다. "Can't feed the bell-beast, Unplayable. Or Hug Sherma." (review_id=207061041)와 "retarded hitboxes" (review_id=207155405)처럼, 이러한 문제들은 게임을 즐기는데 방해를 초래합니다. (207061041, 207155405)
- *인용 검증 실패로 지운 문장 2개*

### 묶음 B (2025-11-07–2025-12-06) · T03 밸런스·난이도 (확정 n=206, 1위)

- 불필요한 장거리를 이동해야 하는 장면이 많아 플레이 시간을 낭비하게 됩니다. 'forces you to walk miles between checkpoints, dying means that you must take a 1 hour hike to return to where you were especially before the third red boss guy where the check point is 4 areas before the actual boss and also the boss can 2 tap u so GL' (review_id=212428691) (212428691)
- *인용 검증 실패로 지운 문장 2개*

### 묶음 B (2025-11-07–2025-12-06) · T06 UI·조작 (확정 n=84, 2위)

- 게임의 조작과 디자인이 원작보다 어렵게 조정되어 플레이어에게 스트레스만 주고 있습니다. "I got to the first boss and died 4x I do not have the time or will to dick around with this style game at my age. " (review_id=212512332) "In an effort to make Silksong mysterious and difficult during the age of online gaming, Team Cherry has erroneously overtuned the game to the point that you are actively punished for trying to play it blind. " (review_id=210453414) (212512332, 210453414)
- 게임의 디자인은 원작보다 덜 재미있게 느껴집니다. "Hollow Knight 1 was a masterpiece through and through. Silksong feels like a chore to play and a downgrade. Waited so many years for nothing. " (review_id=209086069) (209086069)
- *인용 검증 실패로 지운 문장 1개*

### 묶음 B (2025-11-07–2025-12-06) · T07 콘텐츠 부족 (확정 n=84, 3위)

- 일부 리뷰에서 게임의 콘텐츠가 부족하다는 불만이 제기되었습니다. 'Silksong'은 'Hollow Knight'의 콘텐츠가 과도하게 어려워서 재미가 없었다는 의견이 있습니다. (review_id=209081687, review_id=209523756) (209081687, 209523756)
- 다수의 리뷰에서 게임의 QOL (Quality of Life) 문제가 많아 게임 플레이가 매우 곤란하다는 불만이 제기되었습니다. (review_id=211552597, review_id=208807575) (211552597, 208807575)
- 일부 리뷰에서 게임의 반복적인 요소와 지루함이 문제라고 지적되었습니다. (review_id=209426102, review_id=208721154) (209426102, 208721154)

### 전체 수집 기간 · T03 밸런스·난이도 (확정 n=4684, 1위)

- 게임의 난이도가 너무 높아 재미가 없다는 불만이 많습니다. "Every area after the first few feels tuned to punish the player for playing. (첫 번째 몇 지역 이후의 모든 지역은 플레이어가 게임을 즐기는 것에 대한 패널티를 주는 것처럼 느껴진다.)" "The difficulty is too punishing, the checkpoints are too scarcely and inconveniently placed, so backtracking (basically all you do in this game) is a nightmare, and even after getting to the second act, putting 14 hours into this game, i just did not feel like i was getting stronger at all. (난이도가 너무 과도하고 체크포인트가 너무 적고 불편하게 배치되어 있어 뒤로 돌아가게 하는 것이 꿈mares, 게임을 두 번째 액션에 도달했음에도 불구하고 14시간을 들였음에도 불구하고 나는 아무런 강화감도 느끼지 못했다.)" (232012720, 216842600)
- 적과 보스의 위치와 행동 패턴이 불편하다는 불만도 많습니다. "the obnoxious enemy positioning, the flagrant reading of inputs and the unnecessarily difficult boss arenas. (불쾌한 적과 보스의 위치, 명백한 입력 해석, 불필요하게 어려운 보스 영역.)" (223060009)
- 필드에서의 복귀가 너무 어렵다는 불만도 있습니다. "Every area after the first few feels tuned to punish the player for playing. (첫 번째 몇 지역 이후의 모든 지역은 플레이어가 게임을 즐기는 것에 대한 패널티를 주는 것처럼 느껴진다.)" (232012720)

### 전체 수집 기간 · T07 콘텐츠 부족 (확정 n=2043, 2위)

- 게임이 불쾌하게 만들었음 전작은 그래도 피로해도 계속 도전하고 싶었는데 이번작은 블쾌하고 지치게 만듦 (203685325)
- 더 많은 QoL 터치가 필요해, 특히 보스 싸움 후의 긴 돌아가기와 불필요한 도구 리셋이 게임을 지루하게 만듭니다. (223163540, 234796894)
- 보스 싸움 후의 긴 돌아가기와 불필요한 도구 리셋이 게임을 지루하게 만듭니다. (203839566, 204642755, 203935018)

### 전체 수집 기간 · T06 UI·조작 (확정 n=1718, 3위)

- 게임의 난이도가 너무 높아 플레이가 힘들다. 여러 리뷰에서 적과의 전투나 보스전에서 높은 데미지와 긴 런백이 언급된다. 예를 들어, "적과의 전투나 보스전에서 높은 데미지와 긴 런백이 너무 힘들다." (review_id=203852130) (203852130, 205200219, 203823352)
- UI와 조작이 불편하다. 일부 리뷰에서는 키 배치와 다운스태킹 컨트롤의 일관성 부족을 지적한다. 예를 들어, "controls for downthrusting are inconsistent which is terrible in sections that require pogo'ing and the movement/attack keys are horribly placed" (review_id=203555724) (203555724)
- 보스전과 전투에서의 런백이 지나치게 길다. 여러 리뷰에서 이 점이 플레이어의 불만을 증폭시킨다. 예를 들어, "보스 잡으러 가는길이 너무 피곤하고 잡아도 성취감은 ㅈ도 없고" (review_id=205740616) (205740616, 203852130, 205200219)

### 전체 수집 기간 · T02 버그·크래시 (확정 n=429, 4위)

- 게임의 난이도와 버그가 문제로 지적되었습니다. 'Silksong'은 'Hollow Knight'보다 게임 디자인 측면에서 후퇴한 것으로 평가받았습니다. 또한, 일부 보스전은 불가피하게 실패하게 만드는 공격을 가지고 있어 플레이어의 반응속도가 요구됩니다. (206718761, 204414691, 203554930)
- 게임의 버그는 플레이어의 경험을 크게 저해합니다. 'Silksong'은 컨트롤러 문제와 함께 게임 내에서 발생하는 여러 버그로 인해 플레이가 불편함을 느꼈습니다. (203515590, 206519005, 216098722)
- 특히 보스전은 불가피하게 실패하게 만드는 공격을 가지고 있어 플레이어의 반응속도가 요구됩니다. 이는 게임의 재미를 크게 떨어뜨리는 요인으로 지적되었습니다. (206718761, 204414691)

### 전체 수집 기간 · T04 가격·과금 (확정 n=418, 5위)

- 게임의 가격과 과금 방식에 대한 불만이 다수의 리뷰에서 나타났다. 특히, 게임 내에서 필요한 품질 향상 기능들이 비용을 많이 요구하며, 죽을 때마다 돈이 차감되는 점이 문제로 지적되었다. (203825903, 203737683)
- 게임의 과도한 난이도와 이를 통한 과금 방식이 일부 리뷰에서 비판받았다. 특히, 보스 전투와 중간 탐험의 난이도 차이가 크다는 점이 문제로 지적되었다. (203737683, 206347796)
- 게임의 가격 대비 가치가 낮다는 의견이 다수의 리뷰에서 제기되었다. 일부 리뷰에서는 게임을 플레이하는 것조차 즐거움을 찾기 어렵다는 점이 지적되었다. (219036112, 203737683)

### 전체 수집 기간 · T01 성능·최적화 (확정 n=269, 6위)

- 게임은 매우 어렵고 재미가 없으며, 이는 특히 초보자에게 더 심각한 문제를 초래합니다. "Dying 50 times to a boss isn't fun and the issue is also they don't place respawn points right by the boss so you often have to run for a while to get to your destination. Just not rewarding and way too punishing. " (review_id=213760925) (213760925)
- 게임은 기술적으로 미숙하여 컨트롤러 문제와 렉이 자주 발생하여 게임을 즐기는데 방해가 됩니다. "The game feels very raw technically. Constant controller issues and lag are very annoying and prevent you from concentrating and enjoying the game. " (review_id=208716402) (208716402)
- 게임은 반복적인 플레이가 지루하게 만들며, 보스와의 전투는 허무하게 느껴집니다. "spend 30 seconds fighting to the boss, take 2 damage per hit, die, die three more times running back to the boss because it's just as hard to get back from the nearest bench" (review_id=204360937) (204360937)

### 전체 수집 기간 · T08 스토리·연출 (확정 n=79, 7위)

- 스토리나 설정이 흥미롭지 않아 게임을 즐기지 못했습니다. "was excited for a while because i absolutely love hollow knight. then upon playing i immediately realized i did not need more hollow knight because just hollow knight is enough" (review_id=203632061) (203632061)
- 스토리가 명확하지 않아 게임을 즐기지 못했습니다. "Not compelling enough to struggle through the difficulty for a poorly executed and unnecessarily vague story line. If I’m going to rage, make a game worth raging for not an over bloated DLC of the first game. " (review_id=205581658) (205581658)
- 스토리와 설정이 기존 게임과 차별화되지 않았다고 불만을 제기했습니다. "I don't like this game. I've loved HK but from the time I played it I never felt the desire to engage with anything related to this sequel until it's release because I've always felt (and still do) that it didn't need to exist. And now that I've played it I still think the same. " (review_id=204015877) (204015877)
