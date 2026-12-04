# SO-101 삼목 작업대

손목 카메라가 없는 흰색 SO-101 팔로워 한 대가 공급 위치의 정육면체를 집어 3×3 판의 지정된 홈에 놓습니다. 팔로워의 프레임은 흰색, 서보 모터는 어두운색으로 표시합니다. 고정 카메라 `camera1`과 `camera3`의 영상을 수집하고 두 영상 모두 ACT 학습에 사용합니다. 장면 설정, 팔 모델, 물리 판정, 대국 UI와 시범 수집기를 이 폴더에 함께 배포합니다.

## 설치와 실행

기존 `gomoku-vla` 환경에서 저장소 루트 기준으로 한 번 설치합니다. `sim` 폴더만 복사했다면 그 폴더 안에서 `python -m pip install .`을 실행합니다. 설치 후에는 원하는 작업 폴더에서 아래 모듈을 실행할 수 있습니다. 상대 경로로 지정한 결과물은 명령을 실행한 위치에 저장됩니다.

```bat
conda activate gomoku-vla
python -m pip install ./sim
python -m sim
```

macOS에서도 위 설치 명령을 사용합니다. 대국 창과 `--watch` 재생은 MuJoCo의 `mjpython` 실행기가 필요합니다. `conda activate gomoku-vla` 후 `command -v python mjpython`으로 같은 환경의 실행기인지 확인하세요. 입력판에 필요한 Tk는 `python -m tkinter`로 확인할 수 있고, 모듈이 없으면 해당 Conda 환경에 `conda install tk`로 설치합니다.

PowerShell에서 Conda 활성화가 막혀 있으면 저장소 루트에서 다음 명령으로 같은 환경의 뷰어를 열 수 있습니다.

```powershell
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" run --no-capture-output -n gomoku-vla python -m sim
```

뷰어의 **Control**에서 `follower_`로 시작하는 여섯 관절 목표값을 바꿀 수 있습니다. 단위는 라디안입니다. **Rendering**의 카메라 선택으로 각 렌즈의 시야를 확인할 수 있습니다. 초기 자세와 왼쪽 공급 위치는 키프레임 `workcell_home`에 저장됩니다.

## 삼목 대국과 착수 확인

`gomoku-vla`에서 다음 명령을 실행하면 MuJoCo 3D 뷰어와 **삼목 착수** 창이 함께 열립니다. 착수 창에서 **삼목 착수**와 **로봇팔** 모델을 각각 고르고 **시연 시작**을 누르세요. 빈칸을 클릭하면 사람이 흑돌을 놓고, 삼목 모델이 고른 백돌의 좌표로 로봇팔이 움직입니다. 판에는 마지막 수와 현재 목표가 표시됩니다. 시연 중에도 팔이 멈추면 모델을 바꾸고 **선택 적용**을 누를 수 있습니다. 배치에 실패하면 판과 차례가 유지됩니다. 같은 설정으로, 또는 모델을 바꾼 뒤 **다시 착수**를 누르세요. MuJoCo 창의 Enter 키도 재시도합니다. 어느 한쪽 창을 닫으면 시연이 종료됩니다.

```powershell
python -m sim.play --interactive
```

Mac에서는 다음 명령을 사용합니다.

```bash
mjpython -m sim.play --interactive
```

대국에서 ACT 또는 SmolVLA 로봇팔을 선택하면 그리퍼 명령 각도와 실제 위치·속도로 빈 그립을 확인합니다. 빈 그립이면 그 자리에서 새 관측으로 한 번 더 시도합니다. 재시도도 실패하면 같은 차례에서 **다시 착수**를 누를 수 있습니다.

Mac에서는 Tk 입력판을 별도 프로세스에서 실행해 `mjpython`의 Cocoa UI 스레드와 충돌하지 않도록 합니다. 두 창의 착수와 상태는 자동으로 동기화되며, 창을 닫으면 입력판 프로세스도 종료합니다.

### 시연 모델 폴더

기본 조합은 패키지에 포함된 **자가대국 Q-learning**과 **역기구학 (IK)**입니다. 다른 모델은 실행 위치의 `models/` 아래에 저장하고 **새로고침**을 누르세요. 하위 폴더까지 탐색하며, **폴더 선택…**으로 다른 학습 결과 폴더를 바로 열 수도 있습니다. 다음은 여러 실험을 구분하는 배치 예입니다.

```text
models/
  board/seed7.ttt.json
  arm/B2-ACT-4000/
    config.json
    model.safetensors
    policy_preprocessor.json
    policy_postprocessor.json
    … 정규화 통계 등 체크포인트의 나머지 파일
```

| 목록 | 선택 항목과 입력 |
| --- | --- |
| 삼목 착수 | 기본 강화학습 모델, 규칙 기반 제어, 아래 학습기로 저장한 `*.ttt.json` |
| 로봇팔 | IK 또는 ACT·SmolVLA의 `pretrained_model` 폴더 전체. 학습 모델은 `camera1`·`camera3` 영상(640×480), 관절 6개와 목표 좌표 2개를 입력받아 관절 목표 6개를 출력합니다. |

ACT를 쓸 때는 저장소 루트에서 `python -m pip install "./sim[act]"`로 의존성을 설치합니다. 폴더명은 모델 목록에 표시되므로 B2 전용처럼 학습 범위가 좁은 모델은 이름에 목표 칸을 포함하면 식별하기 쉽습니다. `--model-dir 경로`로 시작 폴더를, `--device cuda` 또는 `--device mps`로 ACT 추론 장치를 지정할 수 있습니다. 기본 장치는 CPU입니다.

SmolVLA로 대국할 때는 `--arm-model`에 압축을 푼 `pretrained_model` 폴더를 지정하세요. `--model-dir`에 같은 폴더를 지정하면 로봇팔 목록에서 이 모델을 바로 찾을 수 있습니다. 대국 AI가 칸을 고르면 로봇팔에 해당 칸의 좌표와 착수 지시문이 전달됩니다.

이 브랜치에는 9칸용 `9cells-ACT-100000`과 중앙 칸용 `B2-ACT-4000`의 추론 체크포인트가 포함되어 있습니다. 새 작업 폴더에서는 Git LFS로 두 모델의 가중치와 정규화 통계를 받은 뒤 대국을 실행합니다. 아래 실행 명령은 9칸용 로봇팔과 기본 삼목 모델을 미리 선택합니다.

```powershell
git lfs pull
python -m sim.play --interactive --arm-model models/arm/9cells-ACT-100000
```

이 조합으로 흑이 A1, B1, A2에 차례로 두었을 때 로봇은 B2, C1, A3에 착수해 승리했습니다. 기존 흑돌이 하나 있는 판에서 각 목표 칸을 독립적으로 한 번씩 시험한 결과는 7/9칸 성공이었고, C2와 C3에서는 집은 뒤 안착에 실패했습니다.

### 삼목 강화학습과 평가

모델은 돌을 하나 놓은 뒤의 판을 둔 사람 기준으로 표현하고, 회전·반사로 같은 배치의 가치를 공유합니다. 자가대국에서 승리 보상 1, 무승부 보상 0, 할인율 0.97을 사용하며, 한 수 전의 가치는 다음 차례가 고를 수 있는 최대 가치에 음의 할인율을 곱해 갱신합니다. 시연 때는 빈칸 중 학습 가치가 가장 높은 수를 고릅니다.

기본 모델은 시드 42로 20,000판을 학습해 764개 배치를 저장했습니다. 빈 판에서 상대의 모든 합법적인 응수를 끝까지 열거한 결과 흑으로 71승 2무 0패, 백으로 386승 183무 0패였습니다. 아래 명령은 새 모델을 학습해 선택 폴더에 저장하고 같은 방식으로 평가합니다. 기존 모델을 다시 평가할 때는 두 번째 명령을 사용합니다.

```powershell
python -m sim.board_policy --episodes 20000 --seed 7 --out models/board/seed7.ttt.json
python -m sim.board_policy --evaluate models/board/seed7.ttt.json
```

### 한 수 실행

한 수만 실행할 때는 다음 예시를 사용합니다. 첫 명령은 사람이 B2에 둔 뒤 로봇이 응수하고 카메라 영상을 저장합니다. 둘째 명령은 외부 대국 소프트웨어가 보낸 좌표 C3에 놓습니다. `--moves`는 흑부터 번갈아 둔 기존 착수 순서입니다.

```powershell
python -m sim.play --moves B2 --image outputs/mujoco/reply.png
python -m sim.play --moves B2 --target C3
```

가로·세로·대각선으로 같은 색 큐브 세 개를 연결하면 승리합니다. 아홉 칸이 모두 차고 승자가 없으면 무승부입니다. 한 수 실행에도 `--board-model models/board/seed7.ttt.json`과 `--arm-model models/arm/B2-ACT-4000`을 각각 지정할 수 있습니다. Python에서 외부 엔진을 연결하려면 `from sim.play import Match`로 대국 객체를 만들고, `match.human_move("B2")`로 사람 수를 입력한 뒤 `result = match.robot_move("C3")`로 착수 결과를 받습니다.

반환 JSON의 `board_model`과 `arm_model`에는 설정한 모델이, `target`에는 요청 좌표가 기록됩니다. `observed`는 물리 상태에서 판별한 홈, `error_mm`는 목표 중심까지의 수평 오차입니다. IK는 들어 올림과 정밀 안착을, ACT는 목표 칸 안에 큐브 전체가 들어왔는지를 평가합니다. 두 제어기 모두 바닥 접촉, 정지, 집게 분리, 기존 돌 보존을 확인하고 성공해야 대국 상태를 갱신합니다. 실패하면 `status`에 원인을 기록하며 한 수 실행 CLI는 종료 코드 1을 반환합니다.

MuJoCo 뷰어의 **Rendering → Camera**에서 자유 시점과 두 고정 카메라를 선택할 수 있습니다. 자유 시점은 드래그로 회전하고 마우스 휠로 확대합니다. 기존 명령 `python -m sim.play --interactive --watch`도 같은 공식 뷰어를 엽니다. 한 수 실행에 `--watch`를 붙이면 결과를 본 뒤 창을 직접 닫을 수 있습니다.

대국은 흰색 공급함 중앙에 백돌 한 개를 놓고 시작합니다. 사람이 착수하면 선택한 홈에 흑돌이 나타납니다. 로봇이 착수에 성공하고 대국이 계속되면 다음 백돌 한 개를 공급함 중앙에 채웁니다. 실패한 수를 수동으로 재시도하면 그 차례를 시작할 때의 배치가 복원됩니다. ACT를 선택하면 매 착수마다 정책을 초기화하고 현재 장면의 영상과 관절값으로 최대 331개의 30 Hz 명령을 실행합니다.

## 조작 시범 녹화와 재생

`gomoku-vla`에서 아래 명령으로 같은 빈 판, 팔 자세, 흰 큐브 공급 위치에서 B2와 C3 시범을 수집합니다. `--out`에는 새 폴더 이름을 지정합니다. 이미 생성된 배치는 아래 재생 명령으로 바로 확인할 수 있습니다.

```powershell
python -m sim.demos record B2 C3 --out outputs/mujoco/my_demos
python -m sim.demos replay outputs/mujoco/my_demos/B2
python -m sim.demos replay outputs/mujoco/my_demos/C3 --watch
```

Mac에서 창을 보며 재생할 때는 `mjpython -m sim.demos replay outputs/mujoco/my_demos/C3 --watch`를 사용합니다. 창 없이 실행하는 시범 수집·재생·데이터 변환은 기존 `python` 명령을 사용합니다.

목표별 폴더의 `camera1.mp4`, `camera3.mp4`는 각각 C920e와 INNO2의 640×480 영상입니다. 손목 카메라와 브래킷은 기본 장면에서 제거했습니다. 동영상의 0번 프레임과 `trajectory.npz`의 0번 행이 같은 관측입니다. `time_s`는 실제 물리 시각, `state_rad`는 관측 당시의 여섯 관절값, `action_rad`는 다음 구간 끝의 목표 관절값입니다. 마지막 채널은 그리퍼 각도입니다. `goal_xy`는 A~C 열과 1~3 행을 각각 −1~+1로 변환한 값입니다. 채널 순서는 배치의 `scene.json`에 있습니다.

수집기와 재생기는 초당 30개 명령을 같은 방식으로 적용합니다. 각 관측 직후 이전 명령에서 새 명령까지 선형 보간하고, 2 ms 물리 스텝 16~17개를 진행합니다. `scene.mjb`와 `initial_state.npy`는 배치 전체가 공유하는 물리 모델과 초기 상태입니다. 재생할 때는 녹화 때 사용한 MuJoCo 버전에서 이 상태를 복원하고 저장한 명령을 실행합니다. `matches_recording`은 관절 궤적·시각·착수 판정의 재현 여부이고, `result.success`는 실제 착수의 성공 여부입니다. 실패 시범도 `episode.json`에 결과와 함께 보존합니다.

빈 판의 모든 칸을 시험하거나, 기존 돌이 있는 판에서 빈칸만 시험할 수 있습니다. `--moves`는 흑부터 번갈아 둔 기존 돌을 지정하며, 시험용 공급 큐브의 색은 흰색입니다.

```powershell
python -m sim.demos sweep --out outputs/mujoco/my_sweep
python -m sim.demos record B2 --moves A1 A3 --out outputs/mujoco/my_occupied_demo
python -m unittest sim.check_demos
```

`sweep`은 매번 초기 상태를 복원합니다. `board.csv`에는 행·열별 결과가, `results.csv`에는 요청 칸·실제 안착 칸·집기·분리·중심 오차(mm)·밀려난 기존 돌 목록이 기록됩니다. 착수 실패가 있어도 끝까지 평가한 뒤 종료 코드 1을 반환합니다.

## ACT 학습 데이터 준비

### 한 칸(B2)용 성공 시범 70개

현재 첫 과제는 빈 판의 B2 한 칸에 흰 큐브를 놓는 것입니다. 아래 명령은 서로 다른 초기 장면을 사용해 학습 50개·검증 10개·시험 10개를 자동 수집합니다. 고정된 공급함에서 돌 위치는 X·Y 각 ±3 mm, 돌 회전은 ±5°, 팔의 초기 관절각은 ±2° 범위에서 바뀝니다. 실패 시범은 보관하고 같은 분할에서 재시도해 성공 시범 70개를 확보합니다. 학습·검증·시험에 동일 초기 장면을 공유하지 않습니다.

```bash
python -m sim.collect_act single --target B2
python -m sim.collect_act status
```

원본은 `outputs/mujoco/act_prep_tictactoe/single_B2`에 저장합니다. 같은 명령을 다시 실행하면 저장된 시범을 재사용합니다. 목표를 바꾸려면 `--target C3`처럼 지정하며 `single_C3` 폴더로 분리됩니다. 녹화 결과의 `result.success`와 명령 재생 검증을 모두 통과한 시범만 변환합니다.

```bash
python -m sim.act_data export --source outputs/mujoco/act_prep_tictactoe/single_B2 --dataset outputs/mujoco/act_prep_tictactoe/lerobot_B2
python -m sim.act_data check --dataset outputs/mujoco/act_prep_tictactoe/lerobot_B2
python -m lerobot.scripts.lerobot_train --config_path=outputs/mujoco/act_prep_tictactoe/lerobot_B2/train_config.json --output_dir=outputs/train/gomoku_act_B2_v1 --policy.device=mps
```

### 큐브 주변에서 시작하는 복구 시범 20개 추가

기존 수집이 완료되어 있다면 다음 명령으로 복구 성공 시범 20개를 추가합니다. 원본 70개와 기존 LeRobot 데이터셋은 유지하며, 새 원본은 `recovery_B2`, 합친 데이터셋은 `lerobot_B2_recovery`에 저장합니다.

```bash
python -m sim.collect_act recovery --target B2
python -m sim.act_data augment \
  --source outputs/mujoco/act_prep_tictactoe/single_B2 \
  --recovery outputs/mujoco/act_prep_tictactoe/recovery_B2 \
  --dataset outputs/mujoco/act_prep_tictactoe/lerobot_B2_recovery
```

복구 초기 상태는 두 종류를 각각 10개씩 생성합니다. 첫째는 큐브에서 옆으로 7~11 mm 빗나간 접근 자세이고, 둘째는 큐브를 실은 공급함이 기존 접근 위치에서 7~11 mm 옮겨진 상태입니다. 받침 면에서 그리퍼 끝까지의 초기 목표 높이는 18~24 mm, 그리퍼 관절은 0.18 rad로 설정합니다. 제어기는 그리퍼를 열고 위로 물러난 뒤 현재 큐브 위치를 다시 읽어 집고 B2에 놓습니다. 두 고정 카메라 영상과 관절 상태·명령을 함께 저장합니다. 실제 ACT 실패를 녹화한 데이터가 아니라, 실패 뒤 재접근을 연습하도록 만든 합성 초기 상태입니다.

성공 판정과 명령 재생 검증을 통과한 시범만 합칩니다. 실패 시도는 보관하고 같은 조건 종류로 재시도합니다. 새 데이터셋은 **학습 70개(기존 50 + 복구 20), 검증 10개, 시험 10개**입니다. 검증·시험의 원본 장면과 시범은 바꾸지 않으며 초기 상태가 분할 사이에 중복되는지도 검사합니다. 합친 데이터셋은 새 학습 실험에 사용해야 하며 기존 체크포인트의 행동을 자동으로 바꾸지는 않습니다.

```bash
python -m sim.act_data check --dataset outputs/mujoco/act_prep_tictactoe/lerobot_B2_recovery
python -m lerobot.scripts.lerobot_train \
  --config_path=outputs/mujoco/act_prep_tictactoe/lerobot_B2_recovery/train_config.json \
  --output_dir=outputs/train/gomoku_act_recovery_v1 \
  --policy.device=mps
```

NVIDIA 학습 환경에서는 마지막 옵션을 `--policy.device=cuda`로 바꿉니다. 기본 설정은 새 모델을 학습하며 기존 20,000스텝 모델을 이어 학습하는 명령은 아닙니다. 수집은 같은 명령으로 재개할 수 있지만, 합친 데이터셋과 학습 결과에는 새 출력 경로가 필요합니다. 평가 시에는 `--dataset .../lerobot_B2_recovery`를 지정하고 원본 `single_B2`와 `recovery_B2`도 함께 보관합니다. 기존 시험 10개는 정상 시작 상태의 성능을 보여 주므로, 복구 능력 자체를 확인하려면 학습에 쓰지 않은 별도의 복구 초기 상태 평가가 필요합니다.

학습 후에는 다음 명령으로 검증용 B2 시범 10개의 초기 상태에서 모델을 평가합니다. 검증 결과로 모델을 선택한 후 최종 모델에만 `--split test`를 사용합니다. 평가기는 변환할 때 기록한 원본 폴더를 찾아 복원하므로 `single_B2`와 `lerobot_B2`를 함께 보관합니다.

```bash
python -m sim.act_rollout outputs/train/gomoku_act_B2_v1/checkpoints/010000/pretrained_model --root outputs/mujoco/act_prep_tictactoe --dataset outputs/mujoco/act_prep_tictactoe/lerobot_B2 --device mps --split validation --targets B2 --out outputs/mujoco/act_B2_validation
```

학습한 ACT가 직접 움직이는 모습을 보려면 평가 명령에 `--watch`를 추가합니다. Mac에서는 `mjpython`을 사용합니다. 아래 예시는 시험용 B2 초기 장면 10개를 순서대로 실행하며 각 장면이 끝나면 다음 장면으로 넘어갑니다. 모든 시험이 끝나면 출력 폴더의 `result.json`에서 성공률을 확인합니다. 도중에 창을 닫으면 평가를 중단하고 완성되지 않은 결과는 저장하지 않습니다.

```bash
mjpython -m sim.act_rollout outputs/train/gomoku_act_B2_v1/checkpoints/010000/pretrained_model --root outputs/mujoco/act_prep_tictactoe --dataset outputs/mujoco/act_prep_tictactoe/lerobot_B2 --device mps --split test --targets B2 --watch --out outputs/mujoco/act_B2_test_watch
```

### 집기 감지와 실행 중단 실험

`--grasp-guard`는 시뮬레이션 전용이며 기본값은 `off`입니다. 모델 재학습 없이 기존 체크포인트에 적용합니다. 먼저 `observe`로 기존 ACT 행동을 바꾸지 않고 감지 결과를 확인하세요.

```bash
mjpython -m sim.act_rollout \
  outputs/train/gomoku_act_B2_v1/checkpoints/010000/pretrained_model \
  --root outputs/mujoco/act_prep_tictactoe \
  --dataset outputs/mujoco/act_prep_tictactoe/lerobot_B2 \
  --device mps --split validation --targets B2 --watch \
  --grasp-guard observe \
  --out "outputs/mujoco/act_B2_guard_observe_$(date +%Y%m%d_%H%M%S)"
```

감지기는 첫 닫기 동작만 검사합니다. 실제 그리퍼가 0.15 rad 이상 열린 뒤 목표가 0.02 rad 이하가 되면 최대 0.8초 동안 위치와 속도를 확인합니다. 충분히 닫으라는 명령(−0.06 rad 이하)에서 실제 각도가 목표보다 0.015 rad 이상 열려 있고 속도 절댓값이 0.1 rad/s 미만인 상태가 3틱 유지되면 집기를 추정하고 검사를 끝냅니다. 검사 종료 시 충분한 닫기 명령을 실제 위치가 ±0.006 rad 이내로 따라가고 속도도 안정된 상태가 3틱 유지됐다면 `empty_grasp`로 기록합니다. 그 외의 신호는 `inconclusive`로 기록합니다.

기존 관찰 로그는 Python만으로 다시 판정할 수 있습니다. 실행 결과 폴더를 지정하세요. 초기 그리퍼 위치가 없는 이전 로그에는 녹화 당시의 값을 `--initial-position`으로 전달합니다.

```bash
python -m sim.replay_grasp_guard \
  "outputs/mujoco/act_B2_guard_observe_YYYYMMDD_HHMMSS"
```

`--grasp-guard stop`은 첫 닫기 검사에서 `empty_grasp`가 검출됐을 때만 남은 행동을 취소하고 다음 장면으로 넘어갑니다. 검사 중에는 ACT의 행동을 그대로 실행합니다. 집기 추정 이후 운반 중 놓침은 검사 범위에서 제외합니다. `--teacher-prefix`와 함께 사용할 수 없습니다.

`--grasp-guard retry`는 첫 시도에서 빈 그립이 감지되면 남은 명령을 취소하고, 실패한 자세에서 새 카메라 영상과 관절 상태로 ACT를 다시 실행합니다. 팔과 큐브의 상태는 그대로 이어지며, 그리퍼를 열거나 후퇴할 동작은 ACT가 새 관측에서 예측합니다. 재시도는 한 번이며, 두 번째에도 빈 그립이면 해당 장면을 종료합니다. `result.json`의 `grasp_guard.retries`와 각 시도의 그리퍼 로그로 재시도 여부를 확인할 수 있습니다.

`result.json`의 배치 결과와 `lifted`는 시뮬레이터의 평가값입니다. 판정기에는 그리퍼 피드백만 전달합니다. 틱별 로그에 실제 각도, 속도, 목표 각도와 차이가 기록됩니다. 임계값은 시뮬레이션 초기값이며 실물에서는 빈 그립과 정상 그립을 측정해 보정해야 합니다. 걸림도 위치 차이를 만들 수 있어, 이 규칙은 물체를 들어 올렸다는 것까지 확인하지는 못합니다.

### 전체 9칸용 수집과 공통 데이터 형식

ACT 데이터 변환·학습·평가에는 Python 3.12 이상과 LeRobot 0.7.0이 필요합니다. 저장소 루트에서는 `python -m pip install "./sim[act]"`, 이 폴더만 복사한 경우에는 `python -m pip install ".[act]"`로 같은 환경에 추가합니다. 데스크톱 대국 UI에는 Tk와 그래픽 세션이 필요합니다. 다음 명령은 물리 시범을 수집하고 LeRobot 데이터셋을 생성한 뒤 ACT 순전파까지 검사합니다.

```powershell
python -m sim.collect_act pilot
python -m sim.collect_act full
python -m sim.act_data export
python -m sim.act_data check
```

다른 터미널에서 `python -m sim.collect_act status`를 실행하면 디스크에 저장된 성공·실패 시범 수와 마지막 저장 위치, LeRobot 변환 및 ACT 배치 검증 완료 여부를 확인할 수 있습니다.

기본 결과 경로는 `outputs/mujoco/act_prep_tictactoe`입니다. 8×8 실험 결과는 기존 경로에 보관합니다. `pilot`은 두 가지 공급 자세에서 아홉 칸을 각각 시험합니다. `full`은 칸마다 기본 학습 시범 50개, 복구 시범 20개, 시험 시범 10개를 수집합니다. 전체는 학습 630개와 시험 90개로 성공 시범 720개입니다. 복구 시범은 각 칸에 빈 판으로 두 종류를 10개씩 수집합니다. 기본 시범의 조건은 빈 판, 목표에서 두 칸 떨어진 곳에 돌이 있는 판, 목표 옆에 돌이 있는 판입니다. 중앙 칸은 모든 칸과 인접하므로 두 칸 떨어진 돌을 사용하는 조건에도 빈 판을 씁니다.

트레이 없이 수집하려면 [트레이 없는 배치](layout_no_tray.json)를 사용합니다. 팔로워는 앞쪽 600 mm 긴 변의 정중앙에 설치합니다. 맞은편 C920e는 같은 중심선에서 판 정면을 향해 69° 아래로 봅니다. 짧은 변 쪽 INNO2는 검은 사각형의 흰 큐브와 그리퍼를 봅니다. 기본 트레이 시연과 구분하기 위해 새 출력 경로를 지정합니다.

```bash
python -m sim.collect_act full --layout sim/layout_no_tray.json --root outputs/mujoco/act_prep_no_tray
python -m sim.act_data export --source outputs/mujoco/act_prep_no_tray/full_50_20 --dataset outputs/mujoco/act_prep_no_tray/lerobot
```

전체 9칸 수집에서는 공급함을 고정합니다. 돌 위치는 X·Y 각 ±5 mm, 돌의 수직축 회전은 ±5°, 팔 다섯 관절은 최대 ±2° 범위에서 바뀝니다. 복구 시범에서 돌이 옮겨지는 조건은 돌만 7~11 mm 더 이동합니다. 각 장면의 `condition.json`에는 목표와 시드, `scene.json`에는 실제 적용한 공급 자세와 관절값이 있습니다. 개별 녹화에도 예를 들어 `--seed 42 --supply-mm 3 --yaw-deg 5 --arm-deg 2`를 지정할 수 있습니다. 수집 명령을 다시 실행하면 완성된 에피소드를 재사용합니다. 실패 시범은 원인과 함께 원본에 남기고 같은 분할에서 보충합니다. 처음 세 번의 보충 시도에는 같은 돌 배치를 쓰고, 계속 실패하면 같은 난이도 조건에서 돌 배치도 다시 뽑습니다.

`full_50_20/manifest.json`은 목표·초기 장면·재생 판정·성공 여부를 보관합니다. 원본 폴더에는 두 고정 카메라 영상과 30 Hz 관절 기록이 남습니다. `lerobot/train`과 `lerobot/test`는 각각 독립적인 LeRobot v3 데이터셋입니다. 각 폴더의 `sources.json`이 데이터셋 에피소드 번호를 원본 폴더 및 시드와 연결합니다.

ACT 입력은 두 고정 카메라 영상과 `observation.state` 8개 값입니다. 앞 여섯 값은 라디안 단위 관절 상태이며, 마지막 두 값은 −1~+1 범위의 목표 열·행입니다. `action`은 동일 순서 여섯 관절의 라디안 목표입니다. `check`는 학습 분할 통계로 각 분할을 전처리하고, 에피소드 시작과 끝에서 30스텝 행동 묶음과 패딩을 검사합니다. ACT의 시각 인코더에는 torchvision의 ImageNet ResNet-18 초기 가중치를 사용하며, 행동 예측부는 새로 초기화합니다. CPU 순전파 결과는 `lerobot/act_check.json`에 기록합니다. 모델 가중치 갱신 횟수는 0입니다.

`lerobot/train_config.json`은 LeRobot 0.7.0의 학습 설정입니다. 데이터와 학습 저장 경로는 명령을 실행하는 작업 폴더 기준입니다. 초기 설정은 배치 4, 10,000스텝, 1,000스텝마다 체크포인트 저장이며 학습 결과는 `outputs/train/gomoku_act_v1`에 저장합니다. 아래 명령은 저장소 루트에서 실행합니다.

```bash
python -m lerobot.scripts.lerobot_train --config_path=outputs/mujoco/act_prep_tictactoe/lerobot/train_config.json --output_dir=outputs/train/gomoku_act_v1
```

명시한 `--output_dir`은 이전에 생성한 설정 파일을 사용할 때도 같은 경로에 저장되도록 합니다. 새 실험에는 `--output_dir=outputs/train/gomoku_act_v2`처럼 새 경로를 지정하고 평가 명령의 체크포인트 경로도 함께 바꿉니다. 기존 학습 폴더를 덮어쓰지 마세요.

Apple Silicon Mac에서 학습할 때는 위 명령 끝에 `--policy.device=mps`를 추가합니다. CPU는 `--policy.device=cpu`, NVIDIA GPU는 `--policy.device=cuda`를 사용합니다. 이 학습 명령에는 `mjpython`이 필요하지 않습니다.

기기에 맞게 배치·스텝 수를 조정할 수 있습니다. `outputs/mujoco/act_prep_tictactoe/torch_cache`에 인코더 캐시를 별도로 준비했다면 `check`가 자동으로 찾습니다. 학습에서도 같은 캐시를 재사용하려면 PowerShell에서는 `$env:TORCH_HOME = "$PWD/outputs/mujoco/act_prep_tictactoe/torch_cache"`, Mac에서는 `export TORCH_HOME="$PWD/outputs/mujoco/act_prep_tictactoe/torch_cache"`를 설정합니다. 별도 캐시가 없으면 torchvision 기본 캐시를 사용하며 처음에는 ImageNet 가중치를 다운로드합니다.

### 학습한 체크포인트로 착수 평가

`sim.act_rollout`은 ACT와 SmolVLA 체크포인트를 평가합니다. SmolVLA 환경에 필요한 의존성은 저장소 루트에서 `python -m pip install "./sim[smolvla]"`로 설치할 수 있습니다. 처음 실행할 때 체크포인트가 지정한 SmolVLM 백본 파일을 Hugging Face에서 가져올 수 있어야 합니다. 고정 카메라 두 대로 학습한 SmolVLA에는 `camera1`·`camera3` 영상, 8차원 상태, `Place the white cube in B2.` 형식의 지시문을 전달합니다. 평가 명령에서 체크포인트 경로만 SmolVLA의 `pretrained_model` 폴더로 바꾸면 같은 초기 장면을 사용할 수 있습니다.

학습 서버에서 시험 장면을 가져올 수 없다면, 별도의 초기 장면을 칸당 5개씩 생성해 평가할 수 있습니다. 생성기는 시범 영상이나 교사 행동 없이 MuJoCo 초기 상태와 평가 목록만 저장합니다. 기본 실행 시간은 시도당 15초이며 `--frames`로 바꿀 수 있습니다.

```bash
python -m sim.make_eval_scenes --per-cell 5
```

이 장면으로 평가할 때는 `--root outputs/mujoco/act_prep_tictactoe --dataset outputs/mujoco/act_prep_tictactoe/eval_9cells_5 --split test`를 지정합니다. `--out`으로 장면 저장 폴더를 바꿨다면 평가기의 `--dataset`에는 그 폴더를, `--root`에는 그 상위 폴더를 지정합니다. `--shuffle-seed 42`를 추가하면 각 라운드에서 아홉 칸을 한 번씩 무작위 순서로 평가합니다. 같은 시드를 쓰면 같은 평가 순서를 재현할 수 있습니다.

`--prompt-target`을 추가하면 각 장면을 시작하기 전에 터미널에서 비어 있는 목표 칸을 지정할 수 있습니다. Enter를 누르면 미리 배정된 칸을 사용하며, Q를 입력하면 완료한 장면의 결과를 저장하고 종료합니다. 장면의 초기 상태는 그대로인 채 목표 좌표만 바뀝니다. 직접 지정한 순서는 결과의 `target`에 기록되므로 칸당 5개의 고정 평가와 구분해서 해석하세요.

ACT 평가의 성공 기준은 **목표 칸 배치**입니다. 큐브 전체의 수평 투영이 목표 칸의 경계(인접 칸 중심 사이의 중간선) 안에 있고, 판 바닥에 접촉하며, 집게에서 분리되어 충분히 멈추면 성공입니다. 기존 돌도 각자의 칸에 남아 있어야 합니다. 중심 오차 2 mm 미만과 높이 오차 ±0.5 mm는 ACT 성공 조건에서 제외하며 `error_mm`, `height_error_mm`는 참고 지표로 기록합니다. 들어 올림 여부 `lifted`도 진단용으로 기록합니다. `seating.within_cell`에 큐브 전체가 칸 안에 들어갔는지, `success_criterion`에 `target_cell`을 저장합니다.

기존 시범의 재생 검증을 유지하기 위해 시범 수집·재생과 기본 IK 대국의 정밀 판정은 그대로 사용합니다. 기존 데이터와 모델을 다시 만들 필요 없이 ACT 평가를 새 출력 폴더로 실행하면 새 기준을 적용합니다. 이전 `result.json`은 자동 변경되지 않습니다. 판정 회귀 검사는 `python -m unittest sim.check_scoring -v`로 실행할 수 있습니다.

프로젝트 루트의 `gomoku-vla` 환경에서 체크포인트의 `pretrained_model` 디렉터리를 지정합니다. 전체 9칸 데이터의 체크포인트는 `--split test`로 평가합니다. `--targets`를 생략하면 해당 분할에 기록된 모든 장면을 시험합니다. `--out`에는 새 디렉터리를 지정합니다.

```powershell
python -m sim.act_rollout outputs/train/gomoku_act_v1/checkpoints/010000/pretrained_model --split test --out outputs/mujoco/act_full_test
```

Apple Silicon Mac에서는 다음과 같이 MPS로 평가합니다. 창을 열지 않는 평가이므로 `python`을 사용합니다.

```bash
python -m sim.act_rollout outputs/train/gomoku_act_v1/checkpoints/010000/pretrained_model --device mps --split test --out outputs/mujoco/act_full_test_mac
```

기본 장치는 CPU이며 `--device cuda`도 지원합니다. 요청한 GPU를 사용할 수 없으면 오류로 안내하므로 CPU를 쓰려면 `--device cpu`로 다시 실행합니다. 평가 결과의 `device`에 사용한 장치가 기록됩니다.

평가기는 `sources.json`에 연결한 원본 MuJoCo 초기 상태를 복원합니다. 체크포인트의 전처리와 정규화 통계로 두 고정 카메라 영상, 현재 관절값, 목표 좌표를 처리합니다. 한 번의 예측에서 지정된 개수의 관절 명령을 적용하고, 그 뒤의 관측으로 다음 동작을 예측합니다. 기록된 시범과 같은 시간 동안 실행한 뒤 `result.json`에 실제 안착 칸, 집기·분리, 기존 돌 이동, 목표 중심 오차를 저장합니다.

대국 UI에서 선택한 ACT와 위 평가 명령은 같은 추론·물리 제어 경로를 사용합니다. 여러 초기 장면에서 성공률을 측정할 때는 평가 명령을 사용하세요. 검증 분할에서 `--teacher-prefix 111`을 추가하면 처음 111개 명령을 성공 시범에서 재생한 뒤 ACT에 제어를 넘깁니다. 결과의 `mode`와 각 에피소드의 `handoff`가 보조 실험과 인계 순간의 집기 상태를 표시합니다. 기존 학습 결과를 재평가할 때는 체크포인트와 해당 실험의 원본·분할 데이터를 함께 준비합니다. [첫 ACT 모델 평가와 후속 실험](ACT_BASELINE.md)

## 카메라와 장면 보기

Windows 독립 실행판 `simulate.exe`에서 작업대만 열 때는 메시와 높이 지도가 포함된 MJB 파일을 사용합니다. 아래 두 번째 명령은 MuJoCo 3.3.7의 `simulate.exe`가 PATH에 있을 때 실행합니다. 대국 엔진과 자동 착수 제어는 위의 `sim.play` 명령이 뷰어에 연결합니다. [MuJoCo 공식 뷰어 문서](https://mujoco.readthedocs.io/en/3.3.7/python.html#interactive-viewer)

```powershell
python -m sim --export-mjb outputs/mujoco/tictactoe.mjb
simulate.exe .\outputs\mujoco\tictactoe.mjb
```

| 관측 이름 | 실제 장치 | 위치 |
| --- | --- | --- |
| `camera1` | Logitech C920e | 상판 오른쪽 앞, 228 mm 접착식 거치대 |
| `camera3` | 키트 INNO2 | 상판 오른쪽 뒤, 동일 거치대에 고정부를 근사 |

기존 녹화 해상도인 640×480으로 전체 장면과 두 고정 카메라의 PNG를 출력하거나 기본 배치의 물리 검사를 실행할 수 있습니다.

```powershell
python -m sim --render outputs/mujoco
python -m sim.check_scene -v
python -m sim.check_play -v
```

물리·대국·시범 녹화 회귀 검사는 설치 후 어디서나 실행할 수 있습니다. 데스크톱에서는 별도로 `python -m unittest sim.check_window`를 실행해 두 창의 클릭 입력과 종료 동작도 검사할 수 있습니다.

Mac의 창 검사는 `mjpython -m unittest sim.check_window`로 실행합니다.

ACT 의존성을 설치한 환경에서는 `python -m unittest sim.check_act_runtime -v`로 학습 저장 경로와 평가 장치 옵션을 검사할 수 있습니다.

```powershell
python -m unittest sim.check_scene sim.check_play sim.check_demos
```

## 치수와 좌표

[공급함 형상](docs/desk_600x400x250/tray.png) · [실물 설치도](docs/desk_600x400x250/layout.png) · [작업대 전체](docs/desk_600x400x250/overview.png) · [C920e 시야](docs/desk_600x400x250/camera1.png) · [INNO2 시야](docs/desk_600x400x250/camera3.png)

세계 원점은 판 중심 바로 아래의 책상 표면입니다. +X는 팔로워에서 판 너머로, +Y는 공급함으로, +Z는 위로 향합니다. 판 좌표는 두 카메라에 공통입니다. `A1`은 (+50, −50), `B2`는 (0, 0), `C3`은 (−50, +50) mm이며 모든 홈 바닥은 상판 위 3 mm입니다.

| 항목 | 적용값 | 근거 |
| --- | --- | --- |
| 책상 | 가로 600 × 깊이 400 × 바닥에서 상판까지 250 mm | 상판 두께 20 mm, 무광 흰색 상판과 네 다리 |
| 판 외곽 및 착수 위치 | 150 × 150 × 10 mm, 3 × 3, 간격 50 mm | 출력용 판 STL |
| 원형 홈 | 입구 지름 27 mm, 바닥 지름 23 mm, 깊이 7 mm | 출력용 판의 경사면과 바닥 |
| 흑·백 돌 | 한 변 12 mm, 트레이에 백돌 1개 공급 | 깎인 모서리는 출력용 STL로 표시하며 접촉은 12 mm 상자로 근사. 질량은 개당 1.5 g 가정 |
| 일체형 공급함 | 100 × 80 × 5.4 mm, 평평한 바닥 두께 2.4 mm | 네 귀퉁이 벽은 바닥 위 3 mm. 긴 변 중앙 64 mm와 짧은 변 중앙 44 mm는 개방 |
| 접착식 거치대 2개 | 밑면 110 × 96 mm, 높이 228 mm | 같은 출력 STL을 상판에 고정. 좌표는 받침 밑면 중심 |
| 카메라 렌즈 | 상판 기준 C920e 높이 243 mm·하향 40°, INNO2 높이 237 mm·하향 38° | 거치 위치와 카메라 장착 오프셋을 가정 |

실물 설치 좌표는 **600 mm 앞변의 왼쪽 모서리**를 (0, 0)으로 잡습니다. 오른쪽이 +X, 뒤쪽이 +Y입니다. 아래 표는 상판 위에서 잰 값이며, 위의 시뮬레이터 좌표는 판 중심을 기준으로 합니다.

| 부품 | 앞쪽 왼쪽 모서리 기준 (X, Y), mm | 방향 |
| --- | --- | --- |
| SO-101 | 왼쪽 가장자리의 클램프 중심선 Y = 151 | 상판 안쪽으로 뻗음 |
| 오목판 | 중심 (248, 186) | 변을 책상 변과 평행하게 배치 |
| 로봇용 평바닥 공급함 | 중심 (242, 329) | 긴 변을 +X에서 반시계 18° 회전 |
| C920e 거치대 | 밑면 중심 (518, 74) | 촬영 방향은 +X에서 반시계 156° |
| INNO2 거치대 | 밑면 중심 (525, 324) | 촬영 방향은 +X에서 시계 162° |

실물 설치 후에는 받침 중심 좌표, 회전, 렌즈 높이와 화각을 측정해 맞출 수 있습니다. 카메라 외형과 INNO2의 체결 위치, 조명 및 서보 응답은 근사값입니다. 기존 ACT 체크포인트의 녹화 성능 수치는 이전 환경 기준입니다. 새 책상에서 B2 학습 시범을 수집하려면 `python -m sim.collect_act single --target B2 --root outputs/mujoco/act_desk_600x400x250`를 사용합니다.

배치와 화각은 [layout.json](layout.json)에서 변경할 수 있습니다. 위치는 mm, 각도는 도 단위입니다. 각 카메라의 `base_mm`는 세계 좌표이며 `lens_local_mm`는 거치대 밑면 중심 기준 좌표입니다. 거치대의 로컬 +X는 촬영 방향입니다. 팔의 출력 부품 색은 `follower.plastic_rgba`로 변경합니다. 다른 배치 파일은 `python -m sim --layout 파일경로`로 엽니다.

## 물리 모델과 검증

팔로워의 URDF와 충돌·시각화에 쓰는 STL 13개는 설치 패키지에 포함됩니다. [팔 모델 출처와 라이선스](assets/so101/README.md)

돌은 자유 관절, 중력과 접촉력으로 움직입니다. 판은 평평한 바닥과 홈마다 32조각의 볼록 충돌체를 사용합니다. 공급함의 평평한 바닥과 네 귀퉁이 벽을 각각 볼록 충돌체로 계산합니다. 다섯 군데의 좌표는 시뮬레이터에서 돌을 놓는 초기 위치입니다. 집게 양쪽의 충돌 메시를 길이 방향으로 나눠 돌이 들어갈 공간을 유지합니다. 팔로워의 관절은 위치 제어기로 구동됩니다.

기본 배치 검사는 돌을 9개 홈에 각각 낙하시켜 안착 위치를 확인합니다. 공급 위치에서는 집게 양쪽으로 돌을 집어 책상 위 15 mm 이상 들어 올리는지, 손목을 돌려도 두 고정 카메라의 위치가 유지되는지 확인합니다.

이전 다섯 돌 공급 배치에서는 600 × 400 mm 상판에서 공급 위치 5곳과 착수점 9개의 조합 45개를 기본 IK로 시험했습니다. 모두 착수했고 홈 중심 기준 최대 수평 오차는 0.742 mm였습니다. 다섯 위치에서 C3로 옮기는 동안 2 ms마다 접촉을 검사했으며 팔과 공급함 사이의 접촉은 0회였습니다. 이전 방식으로 공급함 위치와 팔 초기 자세를 조금씩 바꾼 시드 42의 B2 학습용 시범은 331프레임으로 녹화했으며, 명령을 재생했을 때 관절 궤적과 착수 결과가 일치했습니다.

Python에서는 `from sim.scene import load_scene` 후 `model, data = load_scene()`로 같은 모델과 초기 상태를 얻습니다. 돌의 좌표는 `data.body("stone").xpos`, 착수 목표는 예를 들어 `data.site("B2").xpos`에서 m 단위로 읽습니다. 물리 적분 간격은 2 ms입니다.
