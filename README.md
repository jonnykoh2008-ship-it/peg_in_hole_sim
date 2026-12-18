# 모방학습 기반 비정형 초기 자세의 원형 핀 정밀 조립 및 일반화 성능 분석

MuJoCo에서 Doosan A0912와 Robotiq 2F-85로 바닥의 원형 핀을 집어 고정 홀에 삽입한다. 지름 30 mm인 핀은 서 있거나 임의 방향으로 누워 있다. 홀 내경은 31 mm다.

[모듈형 전문가](docs/expert.md)가 핀을 이송하고 기울기와 중심 오차를 순서대로 보정한다. 성공 시연 400개로 [BC와 경량 ACT](docs/training.md)를 학습했다. 정책은 초기·현재 RGB와 관절각으로 다음 5개 명령을 예측한다.

[걸림 감지와 전문가 재시도](docs/recovery.md)는 ACT 검증 기록을 이용한 별도 진단 실험이다. 학습 정책의 성능에 포함하지 않는다.

## 검증 결과

학습에서 제외한 위치 50곳에서 기립·수평을 각각 실행했다. TCP 손실이 없는 BC는 65/100, 기준으로 확정한 TCP 손실 BC는 72/100, 경량 ACT는 94/100에 성공했다. 모델별 최종 시험 200회는 아직 실행하지 않았다.

[학습·검증 재현](docs/training.md) · [실패 분석](docs/evaluation.md) · [모델별 가중치 식별](docs/results/selected.sha256)

[ACT에 파지 TCP 손실을 추가한 비교](docs/evaluation.md)에서는 91/100에 성공해 기존 ACT(94/100)를 유지했다.

[파지 위치와 회전 손실을 함께 적용한 검증](docs/evaluation.md)에서는 BC 69/100, ACT 92/100에 성공해 기존 모델을 유지했다.

## 확정한 비교 계획

직경 간극 1 mm에서 BC와 ACT의 기립·수평별 일반화 성능을 비교한다. [성공 기준](docs/requirements.md#fr-02)은 진입과 안착 모두 XY 오차 0.5 mm 이하를 요구한다. 하이브리드 제어는 후속 과제로 보류한다.

[확대 데이터셋과 재현 명령](docs/dataset.md)은 학습 200개와 검증 50개를 사용한다. 검증 시작점은 모든 학습 시작점에서 5 mm 이상 떨어져 있다. 최종 시험용 위치 50곳은 별도로 예약했다.

## TCP 손실 BC 검증 결과

[500개 에피소드와 재현 명령](docs/dataset.md)으로 파지 TCP 손실을 추가해 학습했다. [검증 100회](docs/evaluation.md) 중 기립 33/50, 수평 39/50으로 총 72회 성공했다. 이전과 같은 검증 50회에서는 기립 성공 수가 늘고 수평 성공 수가 줄었다. 최종 시험은 정책당 200회를 예약했다.

## 확대 BC 검증 결과

학습 200개로 훈련한 뒤 검증 손실이 가장 낮은 264 epoch를 선택했다. [검증 위치 자율 조립](docs/evaluation.md)은 기립 11/25, 수평 22/25로 총 33/50(66%)에 성공했다. 이후 확대 실험과 분리한 예비 결과다.

## 기존 BC 예비 실험

XY 오차 기준을 적용해 학습에 쓰지 않은 위치 6곳에서 두 자세를 각각 시험했다. 전문가는 12/12, 학습 정책은 7/12에 성공했다. [시도별 결과와 실패 분석](docs/evaluation.md)에서 같은 배치에 관절 명령 변화량을 제한한 실험도 비교할 수 있다.

## 코드 구조

모든 명령은 저장소 루트에서 `python -m 패키지.모듈` 형태로 실행한다(예: `python -m tests.check_task`). 결과 경로 `build/`, `docs/results/`는 루트 기준이다.

| 폴더 | 내용 |
|---|---|
| `pih/sim` | 작업 월드(`peg_task`), 로봇 모델 생성(`build_robot`), 월드 v2 변형(`world_v2`), 외력 추정(`sensing`), 영상 기록(`record`) |
| `pih/expert` | S0~S4 탐색 삽입 전문가(`expert_search`), 파지·이송 계획(`expert`, v1 원본이며 S0~S4가 사용) |
| `pih/learning` | 데이터셋 상수, 증강, BC/ACT 정책, 탐색 정책(보류) |
| `scripts/data` | 탐색 시연 수집, 보충 수집, 파지 오차(E0) 측정 |
| `scripts/train`, `scripts/eval` | 탐색 정책 학습·평가(보류) |
| `scripts/measure/v1`, `v2` | 검토 측정 A-1~A-3과 월드 v2 1~5단계 측정·그림 |
| `tests` | 환경·로봇·작업·전문가 점검 |
| `legacy` | Telepix 원본 중 현재 코드가 쓰지 않는 BC/ACT 학습·평가·복구·뷰어·데이터 확장 |

[설치 및 실행](docs/run.md) · [MuJoCo Viewer](docs/viewer.md) · [기능별 문서](docs/README.md) · [성공 기준](docs/requirements.md#fr-02) · [변경 이력](docs/changelog.md)
