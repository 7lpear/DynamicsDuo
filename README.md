# DynamicsDuo
2026-2 Hongik Challenge

SO-101 로봇팔의 검은 큐브 배치 시연과 C920/C920e 기반 9×9 오목판 비전 프로젝트입니다.

## Windows에서 검은 큐브 모델 시연

3대의 카메라로 녹화한 99회 시연을 사용해 SmolVLA를 학습했습니다. 작업은 검은 큐브를 8×8 보드의 왼쪽에서 두 번째 열, 위에서 두 번째 행에 놓는 것입니다.

```powershell
conda activate gomoku-vla
python -m smolvla.rollout_3cam
```

팔로워와 카메라를 녹화 때 위치에 두고 대화형 프롬프트에서 `/start`를 입력하면 팔이 움직입니다. 모델 ZIP 준비, 3대 카메라 녹화와 CPU 추론 옵션은 [Windows 검은 큐브 시연 안내](smolvla/README.md#windows-검은-큐브-시연)에 있습니다.

## 오목판 비전 환경과 실행

Windows PowerShell / Conda `so-arm-101` 환경을 사용합니다.

```powershell
conda activate so-arm-101
python -m pip install -r requirements-vision.txt
python live_dino.py --index 1
```

실행하면 현재 카메라 영상 위에 Grounding DINO 탐지 박스를 표시합니다.
모델은 최초 한 번 로딩하며 분석 중에도 영상은 갱신됩니다. CPU 박스 갱신은 수 초 간격입니다.
`S`: 저장, `P`: 분석 일시정지/재개, `Q`: 종료.

카메라/판 위치가 달라지면 반드시 재보정합니다.

```powershell
python camera_test.py --index 1
python calibrate_board.py captures/새로저장한빈판사진.png
```

동봉한 calibration/board.json은 샘플 사진의 보정값입니다. 다른 설치에 그대로 적용하지 마세요.

## 기본 텔레오퍼레이션 (Windows)

리더암의 움직임을 팔로워암이 따라가게 하려면 PowerShell에서 아래 명령을 실행합니다.
실행하면 팔로워, 리더 순서로 COM 번호를 묻습니다. 현재 노트북 배선은 팔로워 `COM12`, 리더 `COM13`이므로 `12`와 `13`을 차례로 입력하세요.
실행 전 LeLab 등 해당 COM 포트를 사용하는 다른 프로그램의 연결을 중지합니다.

```powershell
conda activate gomoku-vla
python teleoperate.py
```

현재 배선에서 보정값을 읽어 비교하려면 `python teleoperate.py --follower 12 --leader 13 --check-only`로 실행합니다. 점검 후 원격 조작은 `python teleoperate.py --follower 12 --leader 13`으로 시작합니다.

종료는 `Ctrl+C`입니다. 이 명령은 카메라 표시나 녹화 없이 기본 원격 조작만 실행합니다.
`teleoperate.py`는 두 암의 저장된 보정값과 모터 설정이 일치하는지 먼저 확인합니다.
일치하지 않을 때는 기존 파일이 실제로 연결한 두 암의 보정 파일인지 확인하세요.
같은 암이 맞다면 팔로워를 받친 상태에서 아래 명령으로 저장된 값을 모터에 다시 적용합니다.
새 보정을 측정하지 않으며, 적용과 검증이 끝나면 종료합니다. 이후 위의 기본 명령으로 원격 조작을 시작합니다.

```powershell
python teleoperate.py --restore-saved-calibration
```
현재 Windows 녹화 설정은 팔로워 `gomoku_follower_v2`, 리더 `gomoku_leader` 보정 파일을 사용합니다. 이 ID는 각 암의 보정 파일을 가리키므로 COM 번호가 바뀌어도 유지합니다.
다른 보정 ID로 설정한 암을 사용하는 경우에만 해당 ID로 변경하세요.
다른 ID를 지정하려면 `--follower-id 기존팔로워ID --leader-id 기존리더ID`를 명령 뒤에 추가합니다.

카메라를 함께 사용하거나 시연을 녹화하려면 [시연 녹화·재생 안내](smolvla/README.md)를 참고하세요.

## 주요 파일

| 파일 | 기능 |
|---|---|
| camera_test.py | 카메라 미리보기와 원본 사진 저장 |
| calibrate_board.py | 네 교점을 클릭해 9×9 원근 보정 |
| live_dino.py / dino_detector.py | 실시간 영상과 비동기 DINO 탐지 |
| board_calibration.py / detection_utils.py | 공통 보정과 탐지 후처리 |
| detect_grounding_dino.py | 사진 한 장의 DINO 탐지 |
| gomoku_vision/ | OpenCV 격자 자동 검출, 실시간 돌 유무·흑백 구분 |
| test_follower_motion.py | SO-101 관절 확인과 동작 실험 |

## 문서와 현재 진행 상태

- [SO-101 시연 녹화·재생과 SmolVLA 학습](smolvla/README.md) — Mac 환경, 흰 돌 시연 18개, 데이터 준비와 미세조정
- [시연 녹화와 그대로 재생](smolvla/README.md#시연-녹화와-그대로-재생) — 포트·보정, 카메라 원격 조작, 1회/20회 녹화, 저장 경로, 학습 없는 동작 재생
- [OpenCV 오목판·흑백 돌 인식 사용법](gomoku_vision/README.md)
- [실시간 탐지 사용법](LIVE_DINO.md)
- [탐지 모델 비교 결과](detector_benchmark/REPORT.md)
- [검증 이미지](detector_benchmark/validation_contact_sheet.png)
- [로봇 동작과 제한 사항](MOTION_VIEWER.md)

실시간 실행과 사진 실행은 동일한 DinoDetector 엔진과 보정/후처리를 공유합니다.

기존 DINO 경로에서 원통형 백돌은 `bottle cap.` 프롬프트와 돌 크기/중복 필터로 실험했습니다.
개수 3개 제한은 없습니다. DINO 경로의 흑백 분류, 교점 배열 확정, 가림 처리는 후속 작업입니다.

별도 `gomoku_vision/` 도구는 학습 모델 없이 격자를 찾고 빈 판 기준과 원형 경계를
이용해 돌 유무·흑백을 판별합니다. 해당 폴더의 별도 가상환경에서 실행하세요.
판·카메라 이동 후에는 격자와 빈 판 기준을 다시 설정해야 합니다.
강화학습 에이전트 및 실제 로봇 착수 연결은 아직 구현하지 않았습니다.
동일 배치에서 파생한 이미지의 성공은 새 배치나 실제 대국 성능을 보증하지 않습니다.

## 샘플과 로컬 파일

빈 판과 백돌 배치 샘플 2장을 captures/에 포함했습니다. 얼굴 테스트 사진,
새 촬영 이미지, 모델 가중치, 가상환경, 실행 결과는 Git에서 제외합니다.
SmolVLA 학습용 흰 돌 시연 18개는 별도 복사하며, 데이터와 모델 가중치는 Git에 포함하지 않습니다.
다운로드 모델의 이용 조건은 각 모델 제공자의 라이선스를 따릅니다.
뷰어에 포함된 외부 자료는 viewer/의 라이선스 파일을 참고하세요.

모델을 다운로드한 뒤 샘플 사진으로 확인할 수 있습니다.

```powershell
python detect_grounding_dino.py captures/board_20261029_123855_712442.png --rectify --stone-filter
```

## 테스트

하드웨어 없이 회귀 테스트를 실행할 수 있습니다.

```powershell
python -m unittest discover -s tests
python -m unittest discover -s gomoku_vision
```
