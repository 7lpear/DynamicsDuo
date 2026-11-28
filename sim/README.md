# SO-101 오목 작업대

SO-101 팔로워 한 대가 공급 위치의 정육면체를 집어 8×8 판의 지정된 홈에 놓습니다. 장면 설정, 팔 모델, 물리 판정, 대국 UI와 시범 수집기를 이 폴더에 함께 배포합니다.

## 설치와 실행

기존 `gomoku-vla` 환경에서 저장소 루트 기준으로 한 번 설치합니다. `sim` 폴더만 복사했다면 그 폴더 안에서 `python -m pip install .`을 실행합니다. 설치 후에는 원하는 작업 폴더에서 아래 모듈을 실행할 수 있습니다. 상대 경로로 지정한 결과물은 명령을 실행한 위치에 저장됩니다.

```bat
conda activate gomoku-vla
python -m pip install ./sim
python -m sim
```

PowerShell에서 Conda 활성화가 막혀 있으면 저장소 루트에서 다음 명령으로 같은 환경의 뷰어를 열 수 있습니다.

```powershell
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" run --no-capture-output -n gomoku-vla python -m sim
```

뷰어의 **Control**에서 `follower_`로 시작하는 여섯 관절 목표값을 바꿀 수 있습니다. 단위는 라디안입니다. **Rendering**의 카메라 선택으로 각 렌즈의 시야를 확인할 수 있습니다. 초기 자세와 왼쪽 공급 위치는 키프레임 `workcell_home`에 저장됩니다.

## 오목 대국과 착수 확인

`gomoku-vla`에서 다음 명령을 실행하면 MuJoCo 공식 3D 뷰어와 **오목 착수** 창이 함께 열립니다. **오목 착수 창의 빈칸을 한 번 클릭**하면 흑돌이 놓이고 로봇이 백으로 응수합니다. 입력판의 제목에는 현재 차례가, 판에는 마지막 수와 로봇의 목표 칸이 표시됩니다. MuJoCo 창에서 로봇의 동작을 보며 시점을 바꿀 수 있습니다. 두 창은 대기 중과 대국 종료 후에도 열려 있고, 어느 한쪽을 닫으면 대국이 종료됩니다. 착수 실패 시 MuJoCo 뷰어에서 Enter를 누르면 다시 시도합니다.

```powershell
python -m sim.play --interactive
```

한 수만 실행할 때는 다음 예시를 사용합니다. 첫 명령은 사람이 D4에 둔 뒤 로봇이 응수하고 카메라 영상을 저장합니다. 둘째 명령은 외부 대국 소프트웨어가 보낸 좌표 E5에 놓습니다. `--moves`는 흑부터 번갈아 둔 기존 착수 순서입니다.

```powershell
python -m sim.play --moves D4 --image outputs/mujoco/reply.png
python -m sim.play --moves D4 --target E5
```

엔진은 가로·세로·대각선으로 다섯 개 이상 연결하면 승리하는 자유룰을 사용합니다. 즉시 승리하는 수, 상대의 즉시 승리를 막는 수, 열린 연속 돌을 만드는 수 순으로 평가합니다. Python에서 외부 엔진을 연결하려면 `from sim.play import Match`로 대국 객체를 만들고, `match.game.play("D4")`로 사람 수를 입력한 뒤 `result = match.robot_move("E5")`로 착수 결과를 받습니다.

반환 JSON의 `target`은 요청 좌표, `observed`는 놓은 뒤 물리 상태에서 판별한 홈, `error_mm`는 목표 중심까지의 수평 오차입니다. 홈 바닥 접촉과 안착 높이, 정지 속도, 중심 오차 2 mm 미만, 집게 분리, 기존 돌의 안착을 확인하고 성공할 때만 대국 상태를 갱신합니다. 실패하면 `status`와 이탈한 기존 돌의 목록 `displaced`를 반환하고 CLI가 종료 코드 1로 끝납니다.

MuJoCo 뷰어의 **Rendering → Camera**에서 자유 시점과 세 카메라를 선택할 수 있습니다. 자유 시점은 드래그로 회전하고 마우스 휠로 확대합니다. 기존 명령 `python -m sim.play --interactive --watch`도 같은 공식 뷰어를 엽니다. 한 수 실행에 `--watch`를 붙이면 결과를 본 뒤 창을 직접 닫을 수 있습니다.

팔로워는 MuJoCo에서 읽은 큐브 위치와 역기구학으로 제어됩니다. 매 로봇 차례에 공급 위치에 큐브 하나를 준비하고, 판 위의 큐브와 팔 상태는 대국 전체에서 하나의 물리 장면에 유지됩니다.

## 조작 시범 녹화와 재생

`gomoku-vla`에서 아래 명령으로 같은 빈 판, 팔 자세, 흰 큐브 공급 위치에서 B2와 G7 시범을 수집합니다. `--out`에는 새 폴더 이름을 지정합니다. 이미 생성된 배치는 아래 재생 명령으로 바로 확인할 수 있습니다.

```powershell
python -m sim.demos record B2 G7 --out outputs/mujoco/my_demos
python -m sim.demos replay outputs/mujoco/my_demos/B2
python -m sim.demos replay outputs/mujoco/my_demos/G7 --watch
```

목표별 폴더의 `camera1.mp4`, `camera2.mp4`, `camera3.mp4`는 각각 붐·손목·기둥의 640×480 영상입니다. 동영상의 0번 프레임과 `trajectory.npz`의 0번 행이 같은 관측입니다. `time_s`는 실제 물리 시각, `state_rad`는 관측 당시의 여섯 관절값, `action_rad`는 다음 구간 끝의 목표 관절값입니다. 마지막 채널은 그리퍼 각도입니다. `goal_xy`는 A~H 열과 1~8 행을 각각 −1~+1로 변환한 값입니다. 채널 순서는 배치의 `scene.json`에 있습니다.

수집기와 재생기는 초당 30개 명령을 같은 방식으로 적용합니다. 각 관측 직후 이전 명령에서 새 명령까지 선형 보간하고, 2 ms 물리 스텝 16~17개를 진행합니다. `scene.mjb`와 `initial_state.npy`는 배치 전체가 공유하는 물리 모델과 초기 상태입니다. 재생할 때는 녹화 때 사용한 MuJoCo 버전에서 이 상태를 복원하고 저장한 명령을 실행합니다. `matches_recording`은 관절 궤적·시각·착수 판정의 재현 여부이고, `result.success`는 실제 착수의 성공 여부입니다. 실패 시범도 `episode.json`에 결과와 함께 보존합니다.

빈 판의 모든 칸을 시험하거나, 기존 돌이 있는 판에서 빈칸만 시험할 수 있습니다. `--moves`는 흑부터 번갈아 둔 기존 돌을 지정하며, 시험용 공급 큐브의 색은 흰색입니다.

```powershell
python -m sim.demos sweep --out outputs/mujoco/my_sweep
python -m sim.demos record E5 --moves D4 F5 --out outputs/mujoco/my_occupied_demo
python -m unittest sim.check_demos
```

`sweep`은 매번 초기 상태를 복원합니다. `board.csv`에는 행·열별 결과가, `results.csv`에는 요청 칸·실제 안착 칸·집기·분리·중심 오차(mm)·밀려난 기존 돌 목록이 기록됩니다. 착수 실패가 있어도 끝까지 평가한 뒤 종료 코드 1을 반환합니다.

## ACT 학습 데이터 준비

ACT 데이터 변환·학습·평가에는 Python 3.12 이상과 LeRobot 0.7.0이 필요합니다. 저장소 루트에서는 `python -m pip install "./sim[act]"`, 이 폴더만 복사한 경우에는 `python -m pip install ".[act]"`로 같은 환경에 추가합니다. 데스크톱 대국 UI에는 Tk와 그래픽 세션이 필요합니다. 다음 명령은 물리 시범을 수집하고 LeRobot 데이터셋을 생성한 뒤 ACT 순전파까지 검사합니다.

```powershell
python -m sim.collect_act pilot
python -m sim.collect_act full
python -m sim.act_data export
python -m sim.act_data check
```

다른 터미널에서 `python -m sim.collect_act status`를 실행하면 디스크에 저장된 성공·실패 시범 수와 마지막 저장 위치, LeRobot 변환 및 ACT 배치 검증 완료 여부를 확인할 수 있습니다.

기본 결과 경로는 `outputs/mujoco/act_prep`입니다. `pilot`은 두 가지 공급 자세에서 모서리·변·중앙의 8개 좌표를 각각 시험합니다. `full`은 64칸 각각에 서로 다른 조건을 다섯 번 배정합니다. 학습용 세 시범은 빈 판, 목표 주변이 빈 판, 목표 바로 옆에 돌이 있는 판을 한 번씩 경험합니다. 검증과 시험에는 칸마다 별도의 시범을 한 번씩 배정합니다. 초기 장면 하나를 공유하는 여덟 시범은 같은 분할에 들어갑니다.

기본 변동 범위는 공급 큐브의 X·Y 각 ±3 mm, 수직축 회전 ±5°, 팔 다섯 관절 각 ±2°입니다. 각 장면의 `condition.json`에는 목표와 시드, `scene.json`에는 실제 적용한 공급 자세와 관절값이 있습니다. 개별 녹화에도 예를 들어 `--seed 42 --supply-mm 3 --yaw-deg 5 --arm-deg 2`를 지정할 수 있습니다. 수집 명령을 다시 실행하면 완성된 에피소드를 재사용합니다. 실패 시범은 원인과 함께 원본에 남기고 같은 분할에서 보충합니다. 처음 세 번의 보충 시도에는 같은 돌 배치를 쓰고, 계속 실패하면 같은 난이도 조건에서 돌 배치도 다시 뽑습니다.

`full/manifest.json`은 목표·초기 장면·재생 판정·성공 여부를 보관합니다. 원본 폴더에는 세 카메라 영상과 30 Hz 관절 기록이 남습니다. `lerobot/train`, `lerobot/validation`, `lerobot/test`는 각각 독립적인 LeRobot v3 데이터셋입니다. 각 폴더의 `sources.json`이 데이터셋 에피소드 번호를 원본 폴더 및 시드와 연결합니다.

ACT 입력은 손목·기둥 영상과 `observation.state` 8개 값입니다. 앞 여섯 값은 라디안 단위 관절 상태이며, 마지막 두 값은 −1~+1 범위의 목표 열·행입니다. `action`은 동일 순서 여섯 관절의 라디안 목표입니다. `check`는 학습 분할 통계로 세 분할을 전처리하고, 에피소드 시작과 끝에서 30스텝 행동 묶음과 패딩을 검사합니다. ACT의 시각 인코더에는 torchvision의 ImageNet ResNet-18 초기 가중치를 사용하며, 행동 예측부는 새로 초기화합니다. CPU 순전파 결과는 `lerobot/act_check.json`에 기록합니다. 모델 가중치 갱신 횟수는 0입니다.

`lerobot/train_config.json`은 LeRobot 0.7.0의 학습 설정입니다. 데이터 경로는 저장소 루트 기준이며 초기 설정은 배치 4, 10,000스텝, 1,000스텝마다 체크포인트 저장입니다. 실제 학습 시 기기에 맞게 조정할 수 있습니다. 준비한 인코더 캐시는 `outputs/mujoco/act_prep/torch_cache`이며 `check`가 자동으로 찾습니다. 이후 별도 학습 프로세스에서 이 캐시를 재사용하려면 PowerShell에서 `$env:TORCH_HOME = "$PWD/outputs/mujoco/act_prep/torch_cache"`를 설정합니다.

### 학습한 체크포인트로 착수 평가

프로젝트 루트의 `gomoku-vla` 환경에서 체크포인트의 `pretrained_model` 디렉터리를 지정합니다. 먼저 검증 좌표를 비교하고 모델을 고른 다음, 선택된 체크포인트에만 `--split test`를 사용합니다. `--targets`를 생략하면 해당 분할의 64칸을 모두 시험합니다. `--out`에는 새 디렉터리를 지정합니다.

```powershell
python -m sim.act_rollout outputs/train/gomoku_act_v1/checkpoints/010000/pretrained_model --split validation --targets A1 E5 H8 --out outputs/mujoco/act_val_example
```

평가기는 `sources.json`에 연결한 원본 MuJoCo 초기 상태를 복원합니다. 체크포인트의 전처리와 정규화 통계로 손목·기둥 영상, 현재 관절값, 목표 좌표를 처리합니다. 한 번의 예측에서 지정된 개수의 관절 명령을 적용하고, 그 뒤의 관측으로 다음 동작을 예측합니다. 기록된 시범과 같은 시간 동안 실행한 뒤 `result.json`에 실제 안착 칸, 집기·분리, 기존 돌 이동, 목표 중심 오차를 저장합니다.

기본 대국 UI는 역기구학 제어기로 동작합니다. ACT 자체 성능은 위의 평가 명령으로 측정합니다. 검증 분할에서 `--teacher-prefix 111`을 추가하면 처음 111개 명령을 성공 시범에서 재생한 뒤 ACT에 제어를 넘깁니다. 결과의 `mode`와 각 에피소드의 `handoff`가 보조 실험과 인계 순간의 집기 상태를 표시합니다. 기존 학습 결과를 재평가할 때는 체크포인트와 해당 실험의 원본·분할 데이터를 함께 준비합니다. [첫 ACT 모델 평가와 후속 실험](ACT_BASELINE.md)

## 카메라와 장면 보기

Windows 독립 실행판 `simulate.exe`에서 작업대만 열 때는 메시와 높이 지도가 포함된 MJB 파일을 사용합니다. 아래 두 번째 명령은 MuJoCo 3.3.7의 `simulate.exe`가 PATH에 있을 때 실행합니다. 대국 엔진과 자동 착수 제어는 위의 `sim.play` 명령이 뷰어에 연결합니다. [MuJoCo 공식 뷰어 문서](https://mujoco.readthedocs.io/en/3.3.7/python.html#interactive-viewer)

```powershell
python -m sim --export-mjb outputs/mujoco/gomoku.mjb
simulate.exe .\outputs\mujoco\gomoku.mjb
```

| 관측 이름 | 실제 장치 | 위치 |
| --- | --- | --- |
| `camera1` | C920 | 관절식 거치암 |
| `camera2` | INNO1 | 팔로워 집게 고정부 옆 브래킷, 손목 회전과 함께 이동 |
| `camera3` | INNO2 | 판 건너편 고정 기둥 |

기존 녹화 해상도인 640×480으로 전체 장면과 세 카메라의 PNG를 출력하거나 기본 배치의 물리 검사를 실행할 수 있습니다.

```powershell
python -m sim --render outputs/mujoco
python -m sim.check_scene -v
python -m sim.check_play -v
```

물리·대국·시범 녹화 회귀 검사는 설치 후 어디서나 실행할 수 있습니다. 데스크톱에서는 별도로 `python -m unittest sim.check_window`를 실행해 두 창의 클릭 입력과 종료 동작도 검사할 수 있습니다.

```powershell
python -m unittest sim.check_scene sim.check_play sim.check_demos
```

## 치수와 좌표

세계 원점은 판 중심 바로 아래의 책상 표면입니다. +X는 팔로워에서 판 너머 기둥을 향하고, +Y는 팔로워 뒤에서 판을 바라볼 때 왼쪽 공급 위치를 향합니다. +Z는 위쪽입니다. `A1`은 C920 영상의 왼쪽 위 홈이며 `H8`은 오른쪽 아래 홈입니다. 각 site의 높이는 홈 바닥입니다.

| 항목 | 적용값 | 근거 |
| --- | --- | --- |
| 판 외곽 | 180 × 180 × 4 mm | 제공된 출력 도면의 공칭 치수 |
| 착수 위치 | 8 × 8, 중심 간격 22.5 mm | 사진과 사용자 확인. 중심을 한 변에 균일 배치 |
| 원형 홈 | 지름 18 mm, 깊이 2 mm | 사진의 홈 너비와 간격 비율 및 도면 두께에서 추정 |
| 돌 한 개 | 한 변 12 mm의 흑·백 정육면체 | 대각선 약 17 mm로 지름 18 mm 홈에 들어가도록 정한 크기. 외형과 충돌면에 같은 상자를 사용하며 질량 1.5 g과 마찰은 가정값 |
| 공급 위치 | 판 중심 기준 X +1, Y +125 mm | 전체 사진의 판과 돌 위치로 추정. 왼쪽 변에서 돌 중심까지 약 35 mm |
| 고정 렌즈 높이 | 거치암 약 322 mm, 기둥 약 327 mm | 판 외곽을 기준으로 여러 사진의 대응점을 맞춘 추정값 |

11월 27일 전체 사진과 `_03`, `_04`의 판 모서리, 렌즈, 기둥 밑면, 돌 위치를 대조하고 9.9초 영상의 여러 시점에서 설치 방향을 확인했습니다. 고정 카메라의 화각과 화면 회전은 11월 25일 같은 프로젝트의 세 카메라 녹화 첫 프레임을 참고했습니다. 손목 브래킷 오프셋과 광축, 팔로워의 초기 관절각, 조명, 책상 및 주변 모니터 형상은 근사값입니다. 렌즈 왜곡과 실물 서보 응답은 실측 보정 대상입니다.

배치와 화각은 [layout.json](layout.json)에서 변경할 수 있습니다. 위치는 mm, 각도는 도 단위입니다. 손목 렌즈의 위치와 주시점만 팔로워 `gripper` 링크의 로컬 좌표입니다. 다른 배치 파일은 `python -m sim --layout 파일경로`로 엽니다.

## 물리 모델과 검증

팔로워의 URDF와 충돌·시각화에 쓰는 STL 13개는 설치 패키지에 포함됩니다. [팔 모델 출처와 라이선스](assets/so101/README.md)

자유 관절을 가진 돌은 중력과 접촉력으로 움직입니다. 판에는 평평한 홈 바닥과 16조각의 볼록 충돌체로 구성한 홈별 테두리가 있습니다. 집게 양쪽의 충돌 메시를 길이 방향으로 나눠 돌이 들어갈 공간을 유지합니다. 팔로워의 관절은 위치 제어기로 구동됩니다. 팔 링크끼리의 충돌은 비활성화했고 책상·판·돌과의 접촉은 활성화했습니다.

기본 배치 검사는 돌을 64개 홈에 각각 낙하시켜 안착 위치를 확인합니다. 공급 위치에서는 집게 양쪽으로 돌을 집어 책상 위 15 mm 이상 들어 올리는지, 손목을 돌렸을 때 손목 카메라만 이동하는지도 확인합니다.

Python에서는 `from sim.scene import load_scene` 후 `model, data = load_scene()`로 같은 모델과 초기 상태를 얻습니다. 돌의 좌표는 `data.body("stone").xpos`, 착수 목표는 예를 들어 `data.site("D4").xpos`에서 m 단위로 읽습니다. 물리 적분 간격은 2 ms입니다.
