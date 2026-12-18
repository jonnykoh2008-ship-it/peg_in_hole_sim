# BC와 ACT 학습

경량 행동 복제(BC)와 Action Chunking with Transformers(ACT)를 비교한다. 두 정책에 같은 시연 분할, RGB·관절 관측, 행동 단위와 제어 주기를 적용한다. 모델 선택에는 검증 세트만 사용한다. 별도 위치 추정기나 삽입 제어기를 결합하는 실험은 보류한다.

## 경량 ACT 구현

[ACT](../pih/learning/act.py)는 [Zhao 등(2023)](https://arxiv.org/abs/2304.13705)의 조건부 변분 오토인코더(CVAE)와 Transformer 기반 행동 묶음 예측을 이 과제에 맞게 축소했다. BC와 같은 RGB 색상 모멘트, 동작 길이 분류, 시점별 정규화와 출력층을 사용한다. 두 모델 모두 이전 묶음과 겹치지 않게 5개 명령을 순서대로 실행한다. 원 논문의 다중 카메라 ResNet 및 중첩 예측의 시간 앙상블은 사용하지 않았다.

- 학습 중 Transformer 인코더는 관절 상태와 전문가의 5개 명령을 받아 8차원 잠재분포를 계산한다. 마지막 묶음의 패딩은 인코더와 행동 손실에서 제외한다.
- 디코더는 최초·현재 RGB 특징, 관절 상태, 잠재 벡터를 참조해 5개 쿼리에서 다음 관절·그리퍼 명령을 병렬 예측한다. 은닉 차원 32, 어텐션 헤드 4개, 인코더와 디코더는 각각 한 층이다. 검증·추론 시 잠재 벡터는 0으로 고정하며 전문가 행동을 입력하지 않는다.
- [학습](../legacy/train_act.py)은 시드 42, AdamW, 학습률 0.003에서 0.00015까지 코사인 감소, 업데이트당 자세별 16개 시연을 사용한다. 학습 손실은 표준화 행동 L1, KL 발산의 0.1배, 길이 분류 교차 엔트로피의 합이다. 1번째와 25회 간격 및 마지막 업데이트에서 KL 항을 뺀 검증 손실을 비교한다.
- 클라우드 CPU에서 BC 대조군과 ACT는 같은 400개 학습 시연의 증강 특징과 100개 원본 검증 특징을 공유했다. 별도 실행 시에도 시드 42로 같은 전처리를 다시 수행한다. BC의 500 epoch와 ACT의 1,500회 미니배치 업데이트는 학습량이 다르다. 비교 대상은 두 정책 구성의 자율 조립 결과다.

### BC·ACT 파지 위치와 회전 손실

[순기구학](../legacy/tcp.py)으로 예측·전문가 목표 관절각을 각각 TCP 회전행렬로 변환한다. 상대 회전행렬의 반대칭 성분과 대각합에서 atan2로 최단 회전각(0~π rad)을 계산한다. 두 모델 모두 기존 XYZ 손실 가중치 0.025를 유지하고 파지 구간 20개 명령의 평균 회전각에 0.25를 곱해 더했다. 예를 들어 0.1 rad 오차는 손실에 0.025를 더한다. 탐색 없이 정한 실험값이다. 회전 가중치 기본값 0은 이전 동작을 유지한다. 모델별 검증 손실에도 같은 항을 반영했다.

[검사](../legacy/check_tcp.py)는 무작위 자세 32개에서 MuJoCo 회전행렬과 대조하고 수치 미분, 0°·90°·180°에서 각도 및 유한한 기울기를 확인한다. 클라우드 CPU에서 기존 실험의 전처리 특징을 재사용했다. 시드 42와 동일한 입력으로 재현하려면 [기존 실험](#재현)에 이어 아래 명령을 사용한다.

```bash
export MUJOCO_GL=egl
python -m legacy.check_tcp
python -m legacy.train --data build/double/train --validation build/double/val --tcp-weight 0.025 --rotation-weight 0.25 --out build/double/bc_pose.pt
python -m legacy.train_act --tcp-weight 0.025 --rotation-weight 0.25 --out build/double/act_pose.pt
for model in bc_pose act_pose; do
    python -m legacy.evaluate --checkpoint "build/double/$model.pt" --validation build/double/split.csv --out "build/double/${model}_val"
done
python -m legacy.check_models --pose-loss bc
python -m legacy.check_models --pose-loss act
```

### ACT 파지 TCP 손실 비교

기존 ACT와 같은 400개 시연의 증강 특징, 원본 검증 100개, 시드 42, 1,500회 업데이트를 사용했다. `--tcp-weight 0.025`를 주면 표준화 잔차를 절대 관절 명령으로 복원한 뒤 BC와 같은 파지 구간 20개 명령에 XYZ Smooth L1(단위 mm, β=0.5)을 적용한다. 체크포인트 선정에도 같은 항을 더한다. 회전 손실은 없다. 기본 가중치 0의 첫 학습·검증 손실 재현과 추가 항의 기울기 전파, 두 가중치 재로딩 후 검증 손실의 일치를 확인했다.

기본 ACT 실행 결과를 유지한 채 아래 명령으로 추가 실험을 수행한다.

```bash
python -m legacy.train_act --tcp-weight 0.025 --out build/double/act_tcp.pt
MUJOCO_GL=egl python -m legacy.evaluate --checkpoint build/double/act_tcp.pt --validation build/double/split.csv --out build/double/act_tcp_val
python -m legacy.check_models --act-pair
```

### 재현

[500개 데이터 준비](dataset.md) 후 저장소 루트에서 실행한다. 기존 TCP 가중치 0.025의 실험은 데이터셋 문서의 명령을 따른다. 가중치와 평가 폴더 이름은 서로 구별한다.

```bash
export MUJOCO_GL=egl
python -m legacy.train --data build/double/train --validation build/double/val --tcp-weight 0 --epochs 500 --out build/double/plain.pt
python -m legacy.evaluate --checkpoint build/double/plain.pt --validation build/double/split.csv --out build/double/plain_val
python -m legacy.train_act --root build/double --steps 1500 --batch 16 --out build/double/act.pt
python -m legacy.evaluate --checkpoint build/double/act.pt --validation build/double/split.csv --out build/double/act_val
python -m legacy.check_models
```

[비교 검사](../legacy/check_models.py)는 세 모델의 검증 기록 전체와 학습 시드, 좌표, 행동 유한성, 영상 길이를 확인한다. 시드 211의 두 자세에서 일괄 예측과 순차 예측 및 마지막 묶음을 대조한다. TCP 오차는 파지 직전 전문가와 정책의 목표 관절 명령에서 계산한다. 회전 오차는 상대 회전행렬의 각도다. 이 수치는 핀의 실제 회전 오차와 구분한다.

## 기존 BC 구현

[문서 인덱스](README.md) · [FR-05](requirements.md#fr-05) · [실행 안내](run.md)

### 정책

[정책](../pih/learning/policy.py)은 최초 RGB와 현재 RGB, 현재 관절각 7개를 받아 0.2초마다 최대 5개 명령을 예측한다. 첫 장면은 그리퍼가 핀을 가린 뒤에도 참조한다. 각 명령은 절대 관절 목표와 그리퍼 명령이다. 추론에는 전문가 호출, IK, 핀의 실제 위치·축, 접촉력, 시연 단계명이 없다.

- 작은 데이터셋에 맞춰 RGB의 세 가지 색상 차이를 고정식으로 강조하고 공간 모멘트를 집계한다. 학습 가능한 색상 혼합과 MLP가 분포의 크기, 중심, 퍼짐, 상관관계를 특징으로 변환한다. 별도 3D 자세 라벨을 학습하지 않는다. 색상 전처리는 주황색 핀에 맞춰 설계했다.
- 두 자세의 동작 길이가 다르므로 학습 시 시연 길이로 명령 출력층을 나눈다. 추론 시 첫 RGB로 길이를 분류해 218 또는 289스텝 중 하나를 선택한다. 매번 내부 명령 묶음 번호로 출력층을 선택한다. 실제 자세 유형은 전달하지 않는다.
- 각 출력층은 초기·현재 영상 특징과 평균에서 뺀 관절각을 받아 해당 시점의 평균 명령에 더할 표준화 잔차를 예측한다. 명령 분산이 작은 구간은 시연 평균의 영향이 크다. 예상 시간표에서 크게 벗어난 동작이나 장시간 재시도를 학습한 정책은 아니다.

## 학습 RGB 증강

[증강 함수](../pih/learning/augmentation.py)는 시연마다 밝기·채도·대비 계수를 각각 0.9~1.1에서 독립적으로 뽑아 모든 프레임에 공유한다. RGB를 0~1로 변환하고 채도, 대비, 밝기 순으로 조정한다. 프레임·픽셀·채널별 독립 가우시안 잡음(평균 0, σ 0.01)을 더한 뒤 범위를 제한해 uint8로 변환한다. 원본 HDF5와 관절·행동은 유지한다. 검증·테스트·추론에는 적용하지 않는다.

BC는 시드 42로 각 시연의 증강본 4개를 생성해 색상 특징만 저장하고 epoch마다 시연별로 하나를 무작위 선택한다. ACT 구현 시 같은 변환을 사용할 계획이다. 일정상 증강 유무 비교는 제외한다.

클라우드 CPU에서 두 자세의 시드 0, 1로 구성한 4개 시연으로 검사했다. 3 epoch에서는 수평 시연의 예측이 조기에 끝났다. `python -m legacy.train --data build/aug_check --epochs 100 --out build/aug_check/bc.pt` 실행 후 `check_il.check_predictions`로 원본 4개 모두 길이 선택과 마지막 명령 묶음을 확인했다. 이 소규모 점검은 성공률 평가에서 제외했다.

## 파지 TCP 손실

[500개 실험](dataset.md)에서는 두 자세 모두 접근 마지막 명령과 그리퍼 폐쇄 19개 명령에 대해 예측 및 전문가의 6축 목표각(rad)을 [미분 가능한 순기구학](../legacy/tcp.py)으로 변환한다. 기준은 MuJoCo의 `pinch` 사이트다. 기립은 0부터 센 명령 39~58, 수평은 57~76이다. 실제 접촉 후 핀 위치와 목표 파지점은 다를 수 있다.

자세별 기존 손실에 XYZ 좌표별 Smooth L1 평균을 0.025배 더한다. 거리는 mm, 전환점은 0.5 mm다. 이 가중치는 실험 설정이며 최적값을 탐색하지 않았다. 검증에도 같은 손실을 사용하므로 이전 손실 수치와 직접 비교하지 않는다. `--tcp-weight` 기본값 0은 기존 손실이다. 학습 시연 400개부터 전처리 스레드 두 개와 시드 42에서 분기한 시연별 난수열을 쓴다. 추론 입력은 동일하다.

[검사](../legacy/check_tcp.py)는 32개 자세에서 MuJoCo와의 일치 여부, 수치 미분, 500개 시연의 파지 명령 구간을 확인한다. 클라우드 CPU 검사에서 모두 통과했다.

## 이전 250개 BC 체크포인트 선정

[확대본 실행 명령](dataset.md)에서 `--validation build/full/val`을 지정한다. 분할 검사 후 시드 42, AdamW, 학습률 0.01로 학습 시연 200개를 전체 배치로 500 epoch 훈련했다. 각 업데이트 전 증강 학습 손실과 업데이트 후 원본 검증 시연 50개의 손실을 [CSV](results/bc_loss.csv)에 기록했다. 각 자세의 표준화 행동 MSE와 동작 길이 분류 교차 엔트로피를 모두 더한다. 행동 오차는 전문가 관측과 실제 길이에 해당하는 출력층으로 계산한다. 정규화 통계는 학습 데이터만 사용한다. 검증 옵션을 생략하면 마지막 가중치를 저장한다.

클라우드 CPU에서 검증 손실은 첫 epoch 2.617070, 최저 264 epoch 0.113776, 마지막 0.127132였다. 최저 손실의 가중치 한 개를 `build/full/bc.pt`에 저장했다. 다시 불러와 같은 검증 손실과 길이 분류 50/50을 확인했다. [자율 조립 검증](evaluation.md)은 이 가중치로만 실행했다. 성공률 기준으로 여러 가중치를 비교하지 않았다.

## 증강 도입 전 예비 학습과 검증

[학습 코드](../legacy/train.py)에서 시드 42, AdamW, 학습률 0.01, 전체 배치 500 epoch를 사용했다. 시연 길이별로 표준화한 행동 MSE와 길이 분류 교차 엔트로피를 합한다. 마지막 묶음의 패딩은 손실에서 제외한다. 학습 데이터에서만 평균과 표준편차를 계산한다.

클라우드 CPU, Python 3.12, PyTorch 2.7.1+cpu에서 학습 손실은 첫 epoch 2.338730, 마지막 0.022919였다. 검증 세트로 최적 모델을 고르지 않고 사전에 지정한 마지막 가중치 `build/il/bc.pt`를 사용했다. [실제 성공률](evaluation.md)은 별도로 측정했다.

[검사](../legacy/check_il.py)는 저장한 정책을 다시 불러와 같은 관측에 대해 일괄 예측과 한 묶음씩 예측한 결과, 마지막 명령 개수를 확인한다. 현재 작은 네트워크는 CPU로도 학습할 수 있다. 로컬 RTX 3060에서의 재학습은 확인하지 않았다.
