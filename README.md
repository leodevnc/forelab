# Forelab

내 컴퓨터에서 실행하는 시계열 예측 실험 도구입니다. 모델과 글꼴이 포함돼 있어 패키지 설치 후에는 인터넷 연결이나 API 키가 필요 없습니다.

## 저장소를 처음 복제한 경우

Python 3.12 환경에서 저장소 폴더로 이동해 아래 명령을 한 번 실행하세요. 이미 가상환경이 준비된 Mac에서는 이 단계를 건너뛰세요.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 시작하기

1. 프로젝트 폴더에서 터미널을 열고 `./Forelab.command`를 실행합니다. 브라우저가 열리면 샘플 실험 결과가 보입니다. 이후 실행부터는 가장 최근에 완료한 실험을 표시합니다.
2. **CSV 불러오기**에서 파일을 고릅니다. 시간 열과 예측 대상이 맞는지 확인하세요. 데이터셋 이름을 누르면 앞부분을 미리 볼 수 있습니다.
3. **실험 실행**을 누릅니다. 처음에는 기본값으로 실행하고, 다음에는 학습률 또는 에포크를 하나씩 바꿔 보세요.
4. **검증 구간**에서 실제값과 예측을 비교합니다. 같은 데이터와 같은 예측 길이로 실험한 결과는 **실험 기록**에서 나란히 볼 수 있습니다. **미래 예측**에서는 최신 시점 이후의 값을 확인합니다.
5. 종료하려면 실행한 터미널에서 Ctrl+C를 누릅니다. 브라우저 탭을 닫아도 서버는 계속 실행됩니다.

기본 주소는 [127.0.0.1:8765](http://127.0.0.1:8765)입니다. 다른 포트가 필요하면 `.venv/bin/python app.py --port 8766 --open`을 실행하세요.

## 데이터 준비

[시간별 방문자 샘플](example/data.csv)은 가상의 매장 방문자 수 720개를 담고 있습니다. 파일은 첫 행이 열 이름인 CSV 또는 TSV로 준비하세요. UTF-8과 CP949를 지원하며 용량은 최대 10MB입니다.

- 한 행이 한 시점입니다. 여러 숫자 열이 있어도 선택한 열 하나만 모델에 들어갑니다.
- 날짜는 가급적 `2026-06-01 08:00`처럼 입력하세요. 시간 열을 선택하면 날짜순으로 정렬하고 중복 및 불규칙 간격을 검사합니다.
- 시간 열 없이 **행 번호**를 선택하면 파일에 있는 순서대로 읽습니다. 주말이 빠진 데이터 등에도 쓸 수 있습니다. 이때 예측 시점은 행 번호입니다.
- 결측값은 먼저 정리하세요. 최소 행 수는 **입력 길이 + 2 × 예측 길이**입니다. 기본값에서는 144행이 필요합니다. 행 수가 적으면 앱이 길이를 줄여 제안합니다. 학습할 구간을 충분히 확보하는 편이 좋습니다.

## 조절할 수 있는 설정

| 설정 | 기본값 | 범위 | 의미 |
|---|---:|---:|---|
| 입력 길이 | 96 | 16~2,048 | 예측에 참고할 과거 관측값 개수 |
| 예측 길이 | 24 | 1~64 | 한 번에 예측할 미래 시점 수 |
| 학습률 | 0.0001 | 0.000001~0.001 | 한 번의 가중치 갱신 크기 |
| 에포크 | 3 | 1~30 | 전체 학습 구간을 반복하는 횟수 |
| 배치 크기 | 32 | 4, 8, 16, 32, 64 | 함께 학습할 구간 수 |

매번 [Amazon Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny)의 원본 가중치로 시작합니다. CPU에서 빠르게 실험하도록 본체는 고정하고 출력층 `output_patch_embedding`만 AdamW와 분위수 손실로 학습합니다. 훈련 구간에서 한 행씩 옮겨 가며 입력과 정답을 만듭니다. 512개를 초과하면 전체에 걸쳐 균등하게 512개를 선택합니다. 셔플 시드는 42입니다.

맨 끝의 예측 길이만큼은 학습에서 제외합니다. 그 직전까지의 정보로 두 모델이 예측한 중앙값과 실제값을 비교합니다. 미래 예측에는 검증이 끝난 최신 실제값까지 입력하며 추가 학습은 하지 않습니다. 음영은 파인튜닝 모델의 10~90 분위수 추정치입니다. 실제 포함률은 데이터에 따라 달라집니다.

검증 오차는 작을수록 좋습니다. MAE는 절대 오차의 평균, RMSE는 제곱 오차 평균의 제곱근입니다. MAPE는 실제값이 0인 시점을 제외한 절대 백분율 오차 평균입니다. 화살표는 기본 모델 대비 변화율입니다. 한 구간의 결과이므로 여러 번 설정을 고른 뒤에는 새 데이터에서도 확인하세요.

## 저장과 재사용

실험이 완료되면 `local/runs/<실험 ID>/`에 업로드한 파일 전체의 사본, 설정과 결과, 학습한 출력층을 저장합니다. **실험 기록**에서 삭제하면 이 사본도 삭제됩니다. 원본 파일은 그대로 유지됩니다.

**결과 내보내기**에서 검증·미래 예측 CSV, 설정과 지표가 담긴 JSON, 학습한 출력층의 Safetensors 파일을 받을 수 있습니다. 출력층을 새 관측값에 재사용할 때는 아래 예시에서 경로와 열 이름을 바꾸세요. 학습 때와 동일한 간격과 단위를 사용하세요.

```python
import json
from pathlib import Path
from series_data import prepare, read_table
from forecast import predict

run = Path("example")  # 또는 Path("local/runs/실험ID")
cfg = json.loads((run / "result.json").read_text())
table = read_table((run / "data.csv").read_bytes())  # 최신 관측값이 담긴 파일로 변경 가능
series = prepare(table, cfg["data"]["time"], cfg["data"]["target"])
result = predict(series.values, context=cfg["params"]["context"],
                 horizon=cfg["params"]["horizon"], checkpoint=run / "head.safetensors")
print(result["tuned"])
```

학습 동작은 [forecast.py](forecast.py), 파일 처리와 예제 생성은 [series_data.py](series_data.py), 로컬 API는 [app.py](app.py)에 있습니다. 테스트는 `.venv/bin/python -m unittest discover -s tests`로 실행합니다.

## 모델 및 라이선스

모델은 [Chronos-Bolt Tiny 고정 버전](https://huggingface.co/amazon/chronos-bolt-tiny/tree/b2a474ce261ca45f27a2113e01fc731cf34f9095)의 config.json과 model.safetensors를 그대로 사용합니다. [Apache 2.0 라이선스](models/chronos-bolt-tiny/LICENSE.txt)와 [Pretendard 글꼴 라이선스](static/fonts/OFL.txt)를 포함했습니다.
