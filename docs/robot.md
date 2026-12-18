# A0912와 Robotiq 2F-85

[문서 인덱스](README.md) · [FR-01](requirements.md#fr-01) · 결합 및 단일 배치 파지 시험 통과

[실행 안내](run.md)대로 모델을 변환한 후 [검증 코드](../tests/check_robot.py)를 실행한다. 이 단계는 로봇 모델 점검용이다. 홀 삽입과 학습 정책 평가는 별도로 진행한다.

## 모델 생성 과정

[변환 코드](../pih/sim/build_robot.py)가 아래 두 커밋에서 원본 파일을 가져온다.

- [Doosan Robotics doosan-robot2](https://github.com/DoosanRobotics/doosan-robot2/tree/8a17c43590f30ed21b229fa9beb0047e66def641/dsr_description2) · Jazzy의 `urdf/a0912.urdf`와 `mujoco_models/a0912/assets`의 STL 14개
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/robotiq_2f85) · `2f85.xml`과 STL 8개

1. URDF의 DAE 참조를 두산이 제공하는 같은 이름의 STL로 바꾼다. 양쪽 모델 모두 메시 좌표에 0.001을 곱해 m 단위로 사용한다.
2. MuJoCo의 URDF 로더와 `mj_saveLastXML`로 팔의 관절, 관성, 충돌 형상을 MJCF로 변환한다. 팔의 충돌 메시를 화면 표시에도 사용한다. 메시 충돌은 MuJoCo의 볼록 껍질 근사에 따른다.
3. `link_6` 아래에 그리퍼의 `base_mount`를 장착한다. Menagerie의 링크, 패드, 접촉 제외 쌍, 등식 제약, 텐던과 구동기를 유지한다. 별도 어댑터는 가정하지 않았다.

## 제어 기준

| 항목 | 설정 |
|---|---|
| 좌표 | 로봇 바닥 원점, 세계 +Z 위쪽. 위치 m, 각도 rad |
| 마운트 | 플랜지 좌표에서 (0, 0, 0.007) m, 추가 회전 없음 |
| 파지 기준점 | `pinch` 사이트, 플랜지 +Z 방향 0.1558 m. 실제 좌표는 `data.site("pinch").xpos` |
| 팔 입력 | `ctrl[:6]`은 `joint_1`부터 `joint_6`까지 목표 각도. URDF의 관절 범위와 토크 제한 적용 |
| 그리퍼 입력 | `ctrl[6]`은 `fingers_actuator`. 0 열림, 255 닫힘, 시험핀 파지 명령 200. 단위 없는 명령값 |
| 물리 | 1 ms 간격, implicitfast, 로봇 링크에 중력 보상 적용. 시험핀은 중력과 접촉력에 따라 자유롭게 움직임 |

위치 서보 이득은 시뮬레이션용이다. 실제 제어기의 속도 제한과 지연을 재현하지 않았다.

## 검증 결과

클라우드 Debian 13, Python 3.12, MuJoCo 3.3.7에서 측정했다.

| 시험 | 결과 |
|---|---|
| 6축 개별 구동 | 각 축에 +0.05 rad 명령 후 1초 뒤 목표 오차 0.003 rad 미만. URDF로 독립 계산한 플랜지 위치·회전과 일치 |
| 관절 한계 | 각 축의 위치·토크 한계 설정이 URDF와 일치. 전 구간 주행 시험은 수행하지 않음 |
| 빈 그리퍼 개폐 | 패드 중심 간 거리에서 패드 두께를 제외한 추정 간격 85.16 → 0.34 → 85.16 mm |
| 동적 파지 | 지름 30 mm, 높이 70 mm, 질량 60 g의 시험핀 중심 높이가 34.86 mm에서 137.49 mm로 상승. 0.75초간 양쪽 패드 접촉 유지 |
| 내려놓기 | 두 패드와 접촉 해제 후 핀 중심 높이 34.86 mm. 해당 경로에서 손목 간섭과 바닥 충돌 없음 |

이 수치는 고정 위치 한 곳에서 사전에 지정한 두 관절 자세를 보간한 결과다. 시험핀 치수는 [조립 작업](task.md)의 최종 규격으로 확정되지 않았다.
