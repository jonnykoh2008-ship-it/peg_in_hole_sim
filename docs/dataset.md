# 전문가 데이터셋

[문서 인덱스](README.md) · [FR-04](requirements.md#fr-04) · [실행 안내](run.md)

[수집기](../pih/learning/dataset.py)는 [IK 전문가](expert.md)의 명령 직전에 관측을 복사한다. 31 mm 홀에서 시드 0~23의 같은 XY에 기립과 수평을 각각 배치했다. 클라우드에서 48회 시도해 48개 성공 시연을 얻었다. [전체 시도](results/train_attempts.csv)는 실패도 기록하고 HDF5는 성공한 에피소드만 저장한다. 기본 수집 경로는 `build/il/train`이다. 데이터가 섞이지 않게 빈 디렉터리에만 쓴다.

## 500개 시연과 TCP 손실 실험

[새 분할표](results/double_split.csv)는 기존 학습 100곳, 검증 25곳, 시험 50곳을 각각 유지한다. 각 위치에서 기립과 수평을 한 번씩 사용한다.

| 용도 | 위치 | 에피소드 또는 시도 |
|---|---:|---:|
| 학습 | 200 | 성공 시연 400개 |
| 검증 | 50 | 성공 시연 100개와 자율 평가 100회 |
| 최종 시험 | 100 | 정책당 200회 예약 |

[수집기](../legacy/double_dataset.py)는 기존 학습 위치에서 5 mm 이상 떨어진 검증 후보를 시드 10000부터 고른다. 기존 검증·시험 위치와 다른 검증 후보에서 3 mm 이상 떨어지도록 한다. 그다음 시드 150000부터 모든 검증 위치와 5 mm 이상 떨어진 학습 위치를 보충한다. 추가 시험은 300000부터 검증과 3 mm 이상 떨어진 위치를 고른다. 시험과 학습은 좌표 중복을 금지한다. 학습·검증 간 최소 거리는 5.003 mm였다.

기존 250개를 재사용하고 256회를 추가 실행했다. 수평 해제 실패 3곳은 두 자세 모두 제외하고 보충했다. [학습 기록](results/double_train_attempts.csv)과 [검증 기록](results/double_val_attempts.csv)은 재사용한 시연과 신규 시도를 포함한다. 이전 수집에서 탈락한 시연은 이전 기록에만 있다.

### 재현 명령

로봇 모델을 빌드한 프로젝트 루트에서 실행한다. 500개 압축본을 풀었다면 분할 검사부터 시작한다. 직접 수집하려면 기존 250개를 `build/full`에 준비하고 새 경로 `build/double`이 없는 상태에서 첫 명령을 실행한다.

```bash
MUJOCO_GL=egl python -m legacy.double_dataset
python -m legacy.check_split --full build/double
python -m legacy.check_tcp
python -m legacy.train --data build/double/train --validation build/double/val --tcp-weight 0.025 --epochs 500 --device cpu --out build/double/bc.pt
MUJOCO_GL=egl python -m legacy.evaluate --checkpoint build/double/bc.pt --validation build/double/split.csv --out build/double/bc_val
MUJOCO_GL=glfw python -m legacy.view_bc replay --folder build/double/bc_val --seed 235
```

실시간 추론은 마지막 명령의 `replay`를 `policy`로 바꾸고 `--checkpoint build/double/bc.pt`를 추가한다. 최종 시험에는 별도 출력 폴더와 `--test build/double/split.csv`를 사용한다.

## 이전 250개 분할

한 위치에서 기립 1회와 수평 1회를 각각 실행한다. 성공 에피소드 한 개가 HDF5 파일 한 개다. [위치표](results/full_split.csv)에는 위치별 시드와 시작 X, Y(m)를 기록했다. 한 위치의 두 자세와 모든 프레임은 같은 분할에 속한다.

| 용도 | XY 위치 수 | 기립 | 수평 | 사용 |
|---|---:|---:|---:|---|
| 학습 | 100 | 100 | 100 | 학습 중에만 [RGB 증강](training.md) |
| 검증 | 25 | 25 | 25 | 원본 시연과 모델 선택용 자율 실행 위치 |
| 최종 시험 | 50 | 50 | 50 | 시드 1000~1049 예약, 모델별 100회 예정 |

![핀 시작 위치 분포](results/positions.svg)

[수집 코드](../legacy/expand_dataset.py)는 학습 시드 0~99부터 시작하고 예비 평가 100~105를 건너뛰어 부족한 위치를 106부터 보충한다. 검증은 기존 예비 검증과 별도로 204부터 순서대로 탐색한다. 모든 학습 위치에서 5 mm 이상 떨어지고 다른 검증 후보 및 예약 시험 위치에서 3 mm 이상 떨어진 후보만 채택한다. 5 mm는 가까운 초기 위치를 외워 얻는 이득을 줄이기 위한 분할 기준이다. 삽입 성공 판정의 XY 한계는 0.5 mm 그대로다. 시험과 학습은 동일 XY를 금지하며 5 mm 간격은 강제하지 않는다.

학습·검증은 두 자세가 모두 성공한 위치만 채택한다. 따라서 검증 결과는 전문가가 두 자세를 모두 해결한 위치에 한정된다. 시험은 전문가 성공 여부에 따라 선별하지 않는다. [학습 시도](results/full_train_attempts.csv)와 [검증 시도](results/full_val_attempts.csv)의 selected 열이 1인 시연만 사용한다. 핀 시작 좌표와 시드는 분할 검사와 환경 초기화에만 쓰고 정책 입력에서 제외한다.

### 확대본 재현

로봇 모델을 빌드한 후 빈 경로에서 수집한다. 이미 확대본을 내려받았다면 저장소 루트에 압축을 풀고 두 번째 명령부터 실행한다. 기존 예비 학습 시연을 재사용하려면 첫 명령에 `--reuse build/il/train`을 추가한다.

```bash
MUJOCO_GL=egl python -m legacy.expand_dataset
python -m legacy.check_split --full build/full
python -m legacy.train --data build/full/train --validation build/full/val --out build/full/bc.pt --device cuda
MUJOCO_GL=egl python -m legacy.evaluate --checkpoint build/full/bc.pt --validation build/full/split.csv --out build/full/bc_val
```

클라우드 실험에서는 마지막 학습 옵션을 `--device cpu`로 실행했다. 검증은 저장된 전문가 행동을 따라가지 않고 분할표의 시작점에서 정책을 자율 실행한다. 검증 위치와 학습 위치의 최소 거리, 체크포인트의 학습 시드 일치 여부, 시험 시드 혼입 여부를 실행 전에 확인한다.

클라우드 CPU에서 학습 208회, 검증 54회를 시도해 250개 에피소드를 채택했다. 분할 검사에서 초기 상태, 파일 수와 배열 크기, RGB 시점, XY 중복 여부를 확인했다. 검증 위치별 최근접 학습점 거리는 최소 5.012 mm, 평균 6.204 mm였다. 기존 예비 분할은 5 mm 기준에 미달해 새 검증 실행기가 차단하는 것도 확인했다.

## HDF5 에피소드

기립은 T=218, 수평은 T=289다. RGB는 5 Hz, 관절 관측과 명령은 25 Hz다. K=ceil(T/5)이므로 각각 RGB 44장과 58장이다. 예비 48개 합계는 RGB 2,448장과 명령 12,168개다. 물리 스텝은 1 ms다.

| 키 | 크기 | 의미 |
|---|---|---|
| `rgb` | K × 192 × 288 × 3 | 고정 직교 카메라 `policy`의 RGB uint8, 그림자 끔 |
| `rgb_tick` | K | 프레임과 동기화된 명령 번호 0, 5, 10, … |
| `time` | T | 명령 직전 시뮬레이션 시간, 초 |
| `qpos`, `qvel` | 각각 T × 7 | 팔 관절 1~6과 오른쪽 그리퍼 구동 관절, rad 및 rad/s |
| `action` | T × 7 | 팔 절대 목표 6개(rad)와 그리퍼 명령 1개(0~255) |
| `diagnostics/pin` | T × 7 | 핀 위치(m)와 쿼터니언(wxyz) |
| `diagnostics/gap_mm`, `diagnostics/stage` | 각각 T | 패드 간격(mm)과 전문가 단계명 |

속성에는 시드, 초기 자세 유형, 제어 주기, 명령 묶음 길이, 홀 반지름(m), 카메라 이름을 기록한다. `rgb[k]`와 `qpos[rgb_tick[k]]`가 같은 시점이다. 이때부터 최대 5개의 명령이 학습 목표다. 정책에 핀 정답, 접촉, 단계명, 시드나 자세 유형을 입력하지 않는다.

[재생 검사](../legacy/check_il.py)는 각 유형 첫 파일의 저장 명령을 실행해 모든 제어 시점의 관절과 핀 상태를 비교한다. [평가](evaluation.md)는 초기 XY 전체를 묶어 분리한다.

## 예비 실험의 첫 분할

시드마다 같은 XY에 기립과 수평을 모두 배치한다. [분할표](results/split.csv)의 한 행이 두 시도에 해당한다.

| 용도 | 시드 | 위치 수 | 사용 방법 |
|---|---|---:|---|
| 학습 | 0~23 | 24 | 기존 전문가 시연 48개 사용 |
| 검증 | 200~203 | 4 | 성공 시연 7개, 확대 검증에서 제외 |
| 최종 시험 | 1000~1049 | 50 | 모델별 100회 자율 실행 예정 |

예비 평가에 사용한 100~105는 제외한다. 시험 위치는 초기화만 확인하고 모델 선택에 사용하지 않는다. 현재 학습 스크립트는 검증 시연을 자동으로 읽지 않는다.

기존 학습 데이터가 준비된 상태에서 아래 명령을 실행한다. 검증 데이터가 이미 있으면 검사만 실행한다.

```bash
MUJOCO_GL=egl python -m pih.learning.dataset --start 200 --pairs 4 --workers 2 --out build/il/val
python -m legacy.check_split
```

[검사 코드](../legacy/check_split.py)는 초기 XY 중복, 두 자세의 짝, 저장된 초기 핀 상태, 관측과 명령의 배열 크기 및 RGB 시점을 확인하고 `build/il/split.csv`를 생성한다.

검증용 전문가 수집은 기립 4/4, 수평 3/4에 성공했다. 수평 시드 202는 해제 단계 검사에서 실패해 [시도 기록](results/val_attempts.csv)에 남겼다. 해당 시연은 HDF5에서 제외했고 시드를 교체하지 않았다.
