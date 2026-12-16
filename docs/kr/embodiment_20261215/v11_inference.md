# V11 개인 보정량 실험용 해독기

이 파일은 2026년 12월 15일 연구의 건식 전극 평가 모델 17개를 담은 묶음의 사용 설명서다. Python 3.11 이상, NumPy, SciPy, PyTorch가 필요하다. CPU에서 검증했다. 로그인이나 추가 학습이 필요하지 않다. 원본 뇌파는 포함하지 않았다.

## 한 사람의 한 세션

압축을 풀고 `califreeEEG_v11_20261215` 폴더에서 실행한다.

```bash
python -m pip install -r requirements.txt
python scripts/decode_episodic_v11.py --bundle models/soft.pt --describe
python scripts/decode_episodic_v11.py --bundle models/soft.pt --windows session.npy > output.csv
python scripts/decode_episodic_v11.py --bundle models/joint_fold0.pt --windows session.npy --prior prior.npz > calibrated.csv
```

한 번에 한 사람의 EEG만 넣는다. 장비를 다시 착용하면 새 세션을 시작한다. `session.npy`는 기록 순서대로 저장한 `[기록 수, 8, 400]` 실수 배열이다. 한 기록은 자극에 맞춰 200 Hz로 변환한 2초 구간이다. 후보는 9.25 Hz부터 14.75 Hz까지 0.5 Hz 간격의 12개이며 위상과 채널 순서까지 일치해야 한다. Zhu 원자료에서 0.5초의 자극 전 구간을 포함하여 0.64초부터 자르고 6~90 Hz 대역을 처리한 후 기록 안에서 각 채널을 표준화하였다. 입력 채널은 POz, PO3, PO4, PO5, PO6, Oz, O1, O2 순서다. 50 Hz 간섭 억제는 해독기 안에서 수행한다.

`--prior`는 선택 사항이다. 사용할 때에는 평가 시점 이전의 신호 `windows`와 그 신호의 정답 주파수 `hz`를 NPZ에 넣는다. 보정 기록 수만큼 추가 측정이 필요하다. 출력의 `frequency_hz`는 예측 주파수, `zero_based_candidate`는 0부터 센 후보 번호다. 0회 조건에는 이전 기록이나 정답을 미리 주지 않는다. 사용 중 입력된 뇌파는 예측 후 요약하여 다음 예측에 쓰인다.

## 모델 고르기

| 가중치 | 학습에 쓴 기록 |
|---|---|
| `soft.pt` | Zhu를 제외한 Wang, BETA, Dong, Nakanishi에서 배웠다. 과거 후보마다 확률을 반영한다. |
| `hard.pt` | 같은 자료에서 각 기록의 상위 한 후보만 남기도록 학습한 대조군이다. |
| `wet_fold*.pt` | 공통 모델을 고정하고 다른 사람의 Zhu 습식 전극 기록으로만 추가 학습했다. |
| `dry_fold*.pt` | 공통 모델을 고정하고 다른 사람의 Zhu 건식 전극 기록으로만 추가 학습했다. |
| `joint_fold*.pt` | 공통 모델을 고정하고 다른 사람의 Zhu 건식과 습식 전극 기록을 같은 비율로 학습했다. |

`fold0`부터 `fold4`까지는 서로 다른 사용자 집단을 제외한 교차 검증용 모델이다. 위 예시의 `joint_fold0.pt`는 사용법을 보여 주기 위해 선택했다. 보고한 건식 97명의 평균은 각 사람의 두 전극 기록을 모두 제외한 모델로만 계산하였다. 다섯 분할의 점수를 한 사람에게 모두 적용하면 학습 기록이 섞인다. 재현 시 저장소의 `cfeg.embodiment.protocol.folds()`가 반환하는 0부터 시작하는 평가 대상 인덱스를 사용한다. 각 가중치 파일에는 동일한 조건을 세 번 학습한 모델이 들어 있으며 세 점수를 평균해 하나의 후보를 선택한다.

## 코드에서 직접 사용하기

저장소 또는 압축 파일의 `src`를 파이썬 경로에 둔다.

```python
import numpy as np
from cfeg.embodiment.session import EpisodicSession

model = EpisodicSession.load("models/soft.pt")
for window in np.load("session.npy", mmap_mode="r"):
    print(model.step(window)["frequency_hz"])
model.reset()
```

한 세션 안에서 후보별 신호의 합과 가중치만 누적한다. 가중치 재학습, 장비 연결, 자극 시작 시각 자동 검출 기능은 없다. 측정 시각이 변동하거나 강한 잡음이 섞일 때의 성능은 보고서에서 따로 확인한다. 이 묶음은 공개 자료의 오프라인 실험을 재현하기 위한 것이다.
