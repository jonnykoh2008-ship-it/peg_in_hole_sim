# BC와 ACT 검증 결과를 MuJoCo에서 보기

500개 실험의 결과 압축본을 저장소 루트에 풀고 Ubuntu 터미널에서 실행한다. `--folder`에서 초기 배치를 읽고 `--checkpoint`에서 모델 유형을 자동으로 선택한다. 실시간 추론은 두 인자를 함께 맞춰야 한다.

```bash
cd ~/Telepix_IL
source .venv/bin/activate
export MUJOCO_GL=glfw
python -m legacy.view_bc replay --folder build/double/act_val --seed 235
python -m legacy.view_bc policy --folder build/double/act_val --checkpoint build/double/act.pt --seed 235
```

확정 BC는 위 명령의 `act_val`과 `act.pt`를 각각 `bc_val`과 `bc.pt`로 바꾼다. TCP 손실 제외 대조군은 `plain_val`과 `plain.pt`다.

## 이전 BC-264 예시

[실행 환경](run.md)을 준비한 뒤 Ubuntu 데스크톱 터미널에서 실행한다. BC-264.zip을 받은 경우 프로젝트 루트에 풀어 `build/full/bc.pt`와 `build/full/bc_val/results.csv`, 같은 폴더의 NPZ 파일을 준비한다. 로컬에서 [확대 BC 학습 및 검증](dataset.md)을 실행한 경우 그 결과를 그대로 사용할 수 있다.

```bash
cd ~/Telepix_IL
source .venv/bin/activate
export MUJOCO_GL=glfw
test -f build/robot/robot.xml || python -m pih.sim.build_robot
python -m legacy.view_bc replay --seed 235 --speed 0.5 --contacts
```

[Viewer](../legacy/view_bc.py)는 CSV 순서로 선택된 첫 에피소드를 표시한다. 위 명령은 기립 실패로 시작한다. N을 누르면 같은 위치의 수평 성공을 볼 수 있다. 마지막에는 결과를 표시하고 기다린다. 한 건만 선택하면 N도 같은 장면을 다시 실행한다.

```bash
python -m legacy.view_bc replay --pose upright --outcome failed --paused
python -m legacy.view_bc policy --seed 211 --pose lying
```

- replay는 저장 명령을 재실행한다. policy는 CSV에서 초기 배치를 가져와 현재 RGB와 관절 상태로 지정한 모델을 다시 실행한다. 렌더링 환경에 따라 기존 결과와 달라질 수 있다.
- `--outcome success` 또는 `--outcome failed`는 저장된 결과 기준이다. `--folder`로 results.csv 디렉터리, `--checkpoint`로 BC 가중치를 바꿀 수 있다.
- Space는 일시정지·재개, R은 처음부터 재실행, N은 다음 배치, -와 =는 감속·가속(0.125~4배)이다. 배속은 목표값이며 처리 속도에 따라 느려질 수 있다.
- 왼쪽 드래그로 회전, 오른쪽 드래그로 이동, 휠로 확대·축소한다. 창을 닫으면 종료한다.
- `--contacts`는 접촉점과 힘을 표시한다. 별도 표시 상태에서 계산한 시각화다. 화면의 XY 오차·깊이와 접촉 정보는 정책 입력에 포함되지 않는다.

클라우드 MuJoCo 3.3.7과 Xvfb에서 두 모드의 창과 단축키 콜백을 검사했다. EGL에서 수평 211 성공·기립 235 실패의 종료 시간과 결과를 두 모드 모두 기존 검증 기록과 대조했다. 로컬 RTX 3060 화면과 물리 키보드·마우스는 미검증이다.
