# 개인 보정량 비교에 사용한 SSVEP 해독기

2026년 12월 15일 연구용 추론 묶음이다. 학습 코드를 실행하거나 W&B에 로그인할 필요가 없다. 원본 뇌파와 개인정보는 포함하지 않았다.

## 한 세션 처리

압축 해제 후 `califreeEEG_20261215` 폴더에서 실행한다. 이 서버의 저장소에서는 `artifacts/califreeEEG_20261215`에 같은 파일이 있다. Python 3.11 이상과 NumPy, SciPy, PyTorch를 사용한다. 실험 환경의 버전을 `requirements.txt`에 적었다. 코드와 가중치는 CPU에서 실행된다.

```bash
python -m pip install -r requirements.txt
python scripts/decode_embodiment.py --bundle models/v9_zhu_dry.pt --describe
python scripts/decode_embodiment.py --bundle models/v9_zhu_dry.pt --windows session.npy > predicted.csv
```

`session.npy`는 한 사람이 한 번 착용하고 시간순으로 기록한 실수 배열이다. 배열의 형태는 `[기록 수, 8, 400]`이다. 단일 기록 `[8, 400]`도 허용한다. 각 기록은 자극에 동기화하고 200Hz로 변환한 2초 구간이다. 연구에서 사용한 주파수 후보, 신호 구간, 전극 순서와 일치해야 한다. 연속 측정 장비 연결과 자극 시작 시각 검출은 이 코드의 범위에 포함되지 않는다.

Zhu의 채널 순서는 POz, PO3, PO4, PO5, PO6, Oz, O1, O2다. 실험에서는 자극 전 0.5초가 포함된 기록의 0.64초 지점에서 시작했다. 6~90Hz 대역을 처리하고 각 기록에서 채널별로 표준화했다. 이 파일을 넣으면 해독기가 50Hz 간섭을 줄인 뒤 주파수 특징을 계산한다. 입력에 이미 주파수 특징이나 정답을 넣지 않는다. 다른 실험의 채널 순서와 주파수 후보는 각 가중치 옆 JSON을 참조한다.

결과 CSV에서 `frequency_hz`가 선택한 점멸 주파수다. `zero_based_candidate`는 0부터 시작하는 후보 번호다. `prior_labels`와 `earlier_unlabeled`는 각각 사전에 제공한 정답 기록 수와 이미 지나간 미표기 기록 수다. 현재 기록의 예측을 낸 뒤에만 기억이 바뀐다.

## 보정 자료를 일부 제공하는 경우

`--prior support.npz`를 추가한다. 파일에는 앞서 기록한 `windows` 배열과 실제 자극 주파수를 Hz로 표시한 1차원 `hz` 배열이 필요하다. 사전 보정이 없는 실험에는 이 옵션을 쓰지 않았다. 보정 자료와 평가 자료가 겹치면 안 된다.

## 모델 선택

| 파일 | 적용 조건 |
|---|---|
| `v9_zhu_dry.pt`, `v9_zhu_wet.pt` | Zhu 두 전극의 자료를 학습에서 모두 제외한 같은 모델이다. 사용자와 착용 상태가 바뀔 때마다 초기화한다. |
| `v9_beta.pt`, `v9_wang.pt`, `v9_dong2023.pt`, `v9_nakanishi2015.pt` | 파일명에 적힌 데이터셋을 통째로 제외한 평가용 모델이다. |
| `v9_lee_low.pt` | Lee의 낮은 주파수를 포함하는 4Hz 시작 필터다. 평가 전 정한 두 조건 중 이 조건에서 정확도가 높았다. |
| `v9_lee.pt` | 8Hz 시작 필터의 실패를 재현하는 비교 모델이다. |
| `v10_zhu_dry.pt` | 시간 기준 오차에 대응하도록 학습한 후속 모델이다. 강한 분홍 잡음에서는 V9보다 낮았다. |

## 파이썬에서 신호 한 개씩 처리

저장소의 `src`가 파이썬 경로에 있어야 한다. 여러 사람이 동시에 사용하면 사람별로 별도 인스턴스를 생성한다.

```python
import numpy as np
from cfeg.embodiment.live import OnlineSSVEP

decoder = OnlineSSVEP.load("models/v9_zhu_dry.pt")
for window in np.load("session.npy", mmap_mode="r"):
    print(decoder.step(window)["frequency_hz"])
decoder.reset()
```

메모리에 누적하는 값은 과거 신호의 요약 통계다. 모델 가중치는 바뀌지 않는다. 사용 중 잘못된 추정이 쌓이면 성능이 떨어질 수 있다. 공개 자료의 순차 재생에서 평가했으며 실제 장비에서의 동작은 검증하지 않았다.
