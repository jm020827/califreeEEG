# 다른 서버에서 V11 이어가기

## 처음 한 번

Linux에서 Bash와 Python 3.11~3.13의 `venv` 모듈이 필요하다. 실험에 사용한 Python은 3.12다. 처음 설치할 때는 압축 파일, 복원한 자료, CPU 가상환경과 설치 캐시를 위해 약 5 GB의 여유 공간을 권장한다.

~~~bash
git clone https://github.com/jm020827/califreeEEG.git
cd califreeEEG
source scripts/restore_v11.sh
~~~

이미 복제했다면 저장소 루트에서 아래 한 줄로 갱신하고 복원한다.

~~~bash
git pull --ff-only && source scripts/restore_v11.sh
~~~

스크립트는 `.venv-v11`을 만들고 [버전이 고정된 패키지](../../../requirements-v11.txt)를 설치한다. 인증은 `HF_TOKEN` 또는 기존 Hugging Face 로그인을 사용한다. 둘 다 없으면 터미널에 표시되는 입력란에 [비공개 저장소](https://huggingface.co/datasets/jm020827/califreeEEG-v11-state)를 읽을 수 있는 토큰을 입력한다. 입력한 값은 파일에 저장하지 않는다. W&B 인증은 온라인 학습이나 기록 전송 시에만 `wandb login`으로 따로 진행한다.

| 받을 자료 | 실행 명령 | HF 전송량 |
|---|---|---:|
| 추론용 모델 17개와 실행 코드 | `source scripts/restore_v11.sh --inference-only` | 2.7 MB |
| 추론 묶음, 학습 체크포인트 51개, 학습 및 평가 입력, 분할과 개인별 결과 | `source scripts/restore_v11.sh` | 1.26 GB |

패키지 설치 용량은 표에서 제외했다. 내려받은 파일은 Git에서 제외한 `artifacts/`에 둔다. 다른 디스크를 사용하려면 복원 전에 `export CFEG_V11_HOME=/절대경로/califreeEEG-v11`로 지정하고 이후 셸에서도 같은 값을 유지한다. 파이썬은 최초 설치 전에 `export CFEG_PYTHON=python3.12`처럼 지정할 수 있다. 기존 서버용 `env_server.sh`를 따로 불러올 필요가 없다.

## 복원 후 확인

스크립트가 HF 리비전과 SHA-256을 확인하고 `soft.pt`의 채널 및 주파수를 출력한다. 새 터미널에서는 다음 두 줄로 환경과 모델을 확인할 수 있다.

~~~bash
source scripts/env_v11.sh
python scripts/decode_episodic_v11.py --bundle "$CFEG_V11_MODELS/soft.pt" --describe
~~~

개인 신호 입력 형태와 모델 선택은 [추론 안내](v11_inference.md)를 따른다. 아래 명령은 전체 복원 후 저장된 평가 기록으로 [정확도](v11_accuracy.csv), [조건별 비교](v11_paired.csv), [개인 보정량 비교](v11_budget.csv)와 [검증 기록](v11_coverage.json)을 다시 쓴다. 새 학습이나 W&B 전송은 발생하지 않는다. 마지막 명령의 출력이 비어 있으면 Git에 기록된 결과와 같다.

~~~bash
python scripts/summarize_episodic_v11.py
python scripts/cost_episodic_v11.py
git diff -- docs/kr/embodiment_20261215/v11_{accuracy.csv,paired.csv,budget.csv,coverage.json}
~~~

## 이어갈 수 있는 범위

* 전체 복원본에는 Wang, BETA, Dong, Nakanishi, Zhu에서 계산한 입력 특징과 Zhu 평가용 잡음 조건이 들어 있다. 기존 V11 학습이 완료된 상태로 복원된다. `$CFEG_V7_ROOT/generalization/episodic/models` 아래에서 조건별 최적 가중치를 확인할 수 있다. 학습 코드는 완료 표시와 해시가 일치하면 해당 학습을 건너뛴다.
* 새 실험은 기존의 보관본과 구분한다. 별도 경로를 `CFEG_V11_HOME`으로 지정하면 독립된 사본을 만들 수 있다. 기존 파일이 압축 내 파일과 다르면 복원 스크립트가 덮어쓰기 전에 중단한다. 같은 리비전의 압축 파일이 있으면 재사용하며 환경과 파일이 모두 준비된 상태에서는 `source scripts/restore_v11.sh --offline`으로도 검사할 수 있다.
* 실험 중간의 옵티마이저 상태, 원본 뇌파, 과거 REVE 모델 캐시, V6~V10 전체 실행 폴더, 인증 정보와 실행 중인 프로세스는 포함하지 않는다. 신호 전처리를 바꾸거나 원본 신호를 사용하는 배포 묶음 재생성 검사를 하려면 원자료가 필요하다. [이전 W&B 기록](wandb_runs.csv)은 기존 계정에서 확인한다.

복원 기준은 [연구 코드 af672e3](https://github.com/jm020827/califreeEEG/commit/af672e36392af82dfb939c533a34dcd36250d2da)와 [HF 스냅샷 b6c162f](https://huggingface.co/datasets/jm020827/califreeEEG-v11-state/tree/b6c162f896bad89034762311d9bc6cebf2ff3acc)이다. [다운로드 코드](../../../scripts/restore_v11.py)에 두 압축 파일의 SHA-256이 고정돼 있다.
