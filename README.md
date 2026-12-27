# LIBERO-Object 템플릿 실행 폴더

LIBERO-Object의 10과제를 한 가지씩 바꾼 장면 20칸에서 VLA 모델의 성공률을 재는 폴더다. 자기 모델을 붙이려면 어댑터 파일 하나만 쓰면 된다. 실행기, 칸 파일, 요약 코드는 고치지 않는다.

> **바뀐 것 (2026-12-27): `N-same-2`와 `N-same-3`은 같은 물체를 모두 바구니에 넣어야 성공이다.**
>
> - 전에는 하나만 들어가도 성공으로 세고 회차를 끝냈다. 그때 돌린 이 두 칸의 결과는 새 기준의 성공률이 아니므로 다시 돌린다.
> - 이 두 칸은 지시문과 최대 길이도 바뀌었다([1](#1-무엇을-재는가)).
> - 나머지 18칸은 과제 파일, 시작 상태, 지시문, 최대 길이가 그대로다. 이미 돌린 결과를 그대로 쓴다.
> - 요약도 두 가지 바뀌었다. 시뮬레이터 오류로 끝난 에피소드를 실패로 세고, 유지율은 같은 과제와 시작 상태 번호끼리 견준다([7](#7-요약-읽기와-결과-넘기기)). 이미 돌린 결과는 요약만 다시 하면 된다.
> - 전에 이 두 칸을 돌린 실행 폴더가 있으면 [6.6](#66-2026-12-27-전에-돌린-폴더-이어-쓰기)을 본다.

이 문서 하나로 준비, 모델 붙이기, 실행, 결과 정리까지 할 수 있게 썼다. 순서대로 따라가면 된다.

1. [무엇을 재는가](#1-무엇을-재는가)
2. [준비](#2-준비)
3. [5분 확인: 가짜 모델로 한 번 돌리기](#3-5분-확인-가짜-모델로-한-번-돌리기)
4. [내 모델 붙이기](#4-내-모델-붙이기)
5. [기준 칸(E1-0)부터 확인](#5-기준-칸e1-0부터-확인)
6. [본 실행](#6-본-실행)
7. [요약 읽기와 결과 넘기기](#7-요약-읽기와-결과-넘기기)
8. [주의할 점](#8-주의할-점)
9. [예시: π0.5 어댑터](#9-예시-π05-어댑터)
10. [문제 해결](#10-문제-해결)
11. [파일 목록](#11-파일-목록)

## 1. 무엇을 재는가

구조는 프로세스 둘이다.

```
[LIBERO 환경, Python 3.8]                      [모델의 환경]
run_cells.py  ── 원본 관측, 지시문, seed ──▶   serve_adapter.py + 내 어댑터 파일
(시뮬레이터)  ◀── 행동 (N, 7) ──────────────   (전처리, 모델 추론, 후처리)
```

- **실행기**(`run_cells.py`)는 장면을 세우고, 어댑터에 행동을 묻고, 받은 행동을 실행하고, 에피소드마다 한 줄을 기록한다.
- **어댑터**는 모델마다 하나 쓰는 파일이다. 화면과 상태를 모델 입력으로 바꾸고, 모델을 돌리고, LIBERO 행동을 돌려준다.
- 두 프로세스는 파이썬 환경이 달라도 된다. LIBERO는 Python 3.8과 옛 numpy를 쓰므로, 모델의 환경과 따로 두는 것이 보통이다.

에피소드 규칙은 모든 모델에서 같다.

| 규칙 | 값 |
|---|---|
| 시작 상태 | 과제마다 50개. LIBERO의 공식 시작 상태에서 만들었다(`AN-Obj`, `AN-Pos`는 LIBERO-PRO가 공개한 것) |
| 대기 | 처음 10스텝은 실행기가 `[0,0,0,0,0,0,-1]`을 실행한다(물체가 가라앉는 시간). 어댑터에 묻지 않는다 |
| 최대 길이 | 대기 뒤, 넣어야 할 물체 하나마다 280스텝(어댑터의 행동을 실행하는 스텝). `N-same-2`는 560, `N-same-3`은 840, 나머지는 280 |
| 화면 | 정면과 손목, 각각 256×256 |
| 성공 판정 | LIBERO의 판정 그대로. 과제 파일의 목표에 적힌 물체가 **모두** 바구니에 들어간 스텝에서 성공으로 끝난다. `N-same-2`와 `N-same-3`의 목표에는 같은 물체 2개, 3개가 모두 적혀 있다. 여기서 "들어갔다"는 **물체의 중심이 바구니 안쪽 상자(가로세로 12.2 cm, 바구니 바닥부터 높이 약 14 cm까지)에 있다**는 LIBERO의 판정이다. 그리퍼가 물체를 놓았는지는 보지 않는다. 물체끼리 포개져 중심이 상자 위로 올라가면 바구니에 얹혀 있어도 들어간 것으로 세지 않는다 |
| 환경 seed | 7 |

### 칸 20개

모든 칸의 과제는 "대상 물체를 집어 바구니에 넣기"다. 기준 칸은 원래의 LIBERO-Object이고, 나머지는 거기서 한 가지만 바꿨다. 대상을 여러 개로 늘린 칸은 그 물체를 모두 넣는다.

| 칸 | 축 | 바꾼 것 | 에피소드 수 |
|---|---|---|---|
| `E1-0` | 기준 | 없음. 원래의 LIBERO-Object 10과제 | 500 |
| `AN-Pos` | 자세 | LIBERO-PRO가 공개한 위치 변형 파일 그대로(물체 자리를 서로 바꿈) | 500 |
| `P-xy-1` / `P-xy-2` / `P-xy-3` | 자세 | 대상을 x 방향으로 7 / 14 / 21 cm 옮김. 새 자리와 겹치는 물체는 장면에서 뺌 | 500 / 500 / 453 |
| `P-yaw-45` / `P-yaw-90` / `P-yaw-180` | 자세 | 대상을 수직축으로 45 / 90 / 180도 돌림 | 500씩 |
| `P-tilt` | 자세 | 대상을 90도 눕힘 | 399 |
| `P-z-low` / `P-z-high` | 자세 | 대상을 접시 위 / 흰 수납 상자 위에 올림 | 418 / 464 |
| `AN-Obj` | 겉모습 | LIBERO-PRO가 공개한 물체 변형 파일 그대로 | 500 |
| `A-color-1` / `A-color-2` | 겉모습 | 대상의 색상을 90 / 180도 돌림 | 500씩 |
| `A-design` | 겉모습 | 대상의 겉면 디자인을 바꿈. 과제 2(샐러드 드레싱)만 있다 | 50 |
| `T-new` | 종류 | 대상을 어느 과제에도 없던 물체로 바꿈(과제 0~4는 macaroni and cheese, 5~9는 popcorn). **지시문도 바뀐다** | 500 |
| `N-same-2` / `N-same-3` | 개수 | 대상과 같은 물체를 모두 2 / 3개로 늘림. 모두 넣어야 성공. **지시문도 바뀐다**: `put both alphabet soups in the basket` / `put all three alphabet soups in the basket` | 497 / 495 |
| `N-dist-less` | 개수 | 방해물을 대상과 가까운 둘만 남김 | 500 |
| `N-dist-more` | 개수 | 그 장면에 없던 식료품 셋을 더함 | 495 |

- 합계는 9,271회다.
- 500보다 적은 칸은 바꾼 장면이 안정되지 않은 시작 상태를 뺀 것이다. 뺀 것은 `built/<칸>/cell.json`의 `usable`에 없다.
- 여러 축을 함께 바꾼 조합 칸은 아직 없다. 단일 축 결과를 본 뒤에 만든다.

## 2. 준비

필요한 것은 셋이다.

- 이 폴더. GitHub에서 받는다. 끝에 이름을 주면 이 문서의 명령과 같은 이름(`libero_template_kit`)으로 폴더가 생긴다.

  ```bash
  git clone https://github.com/meang123/libero_templete.git libero_template_kit
  ```

- LIBERO 환경(Python 3.8)
- 자기 모델의 환경. 모델이 LIBERO-Object에서 동작하는 체크포인트를 갖고 있어야 한다.

### 2.1 LIBERO 환경

이미 LIBERO 평가 환경이 있으면 그것을 써도 된다. 없으면 아래처럼 새로 만든다. 우리가 확인한 조합은 Python 3.8.20, LIBERO 커밋 `f78abd6`, 이 폴더의 `requirements-libero.txt`다. torch는 필요 없다.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
git -C LIBERO checkout f78abd68ee283de9f9be3c8f7e2a9ad60246e95c

python3.8 -m venv libero-env          # python3.8이 없으면 아래 '없을 때'를 본다
source libero-env/bin/activate
pip install -r libero_template_kit/requirements-libero.txt pytest

export PYTHONPATH=$PWD/LIBERO:$PYTHONPATH   # LIBERO는 설치하지 않고 경로로 준다
```

`PYTHONPATH`는 실행기를 돌리는 터미널마다 있어야 한다.

- 위 명령은 `libero_template_kit` 폴더가 놓인 곳에서 돌린다(`$PWD/LIBERO`가 그 자리를 가리킨다).
- 시스템에 `python3.8`이 없을 때는 `python3.8 -m venv` 줄만 아래 둘 중 하나로 바꾼다. 나머지 줄은 같다.
  - uv: `uv venv --python 3.8 --seed libero-env` (`--seed`가 있어야 `pip`가 들어간다. 이 방법으로도 같은 판이 설치되는 것을 확인했다)
  - conda: `conda create -n libero-env python=3.8 -y` 뒤에 `source` 줄 대신 `conda activate libero-env` (이 방법은 우리가 돌려 보지 않았다)
- 디스크는 LIBERO 약 0.75 GB, 환경 약 1.3 GB, 이 폴더 약 0.3 GB를 합쳐 약 2.3 GB가 든다. LIBERO를 받는 데 몇 분 걸린다.
- `evdev`는 설치할 때 소스에서 빌드된다. C 컴파일러가 없는 컨테이너에서는 이 줄에서 실패할 수 있다(그런 환경에서 돌려 본 것은 아니다).

### 2.2 설정 파일, 무결성 확인, 시험

LIBERO 환경에서, 이 폴더 안에서 돌린다.

```bash
cd libero_template_kit
python libero_config.py        # LIBERO의 경로를 찾아 libero_config/config.yaml을 쓴다
python verify_cells.py         # 받은 파일이 우리 것과 같은지 확인한다
python -m pytest -q tests      # 시험
```

- `verify_cells.py`는 맞으면 `ok: every file matches MANIFEST.sha256 and every cell matches its cell.json`을 적고 0으로 끝난다. 어긋난 파일이 있으면 이름을 적고 1로 끝난다. 그때는 폴더를 다시 받는다.
- 시험은 모두 통과해야 한다. `openpi_client`가 없는 환경에서는 π0.5 예시의 시험을 건너뛰고, 큰 묶음 시험도 기본으로는 건너뛴다(건너뜀 2개).
- 실행기는 `libero_config/config.yaml`을 스스로 찾으므로 `LIBERO_CONFIG_PATH`를 따로 줄 필요가 없다.
- 나중에 자기 어댑터나 `runs/`를 더한 뒤 `verify_cells.py`를 돌리면, 더한 파일마다 `note: not in MANIFEST.sha256: ...` 한 줄이 나온다. 알림일 뿐이고 문제가 아니다.

### 2.3 렌더링

실행기는 `MUJOCO_GL`이 없으면 `egl`로 둔다. GPU가 여러 장이면 `MUJOCO_EGL_DEVICE_ID`로 그릴 GPU를 고른다.

어떤 렌더러로 그렸는지는 실행 폴더의 `run_meta.json`에 `machine.renderer`로 남는다. **첫 실행 뒤에 이 값을 꼭 본다.** NVIDIA EGL이 없는 컨테이너에서는 오류 없이 CPU 렌더러(`llvmpipe`)로 넘어가는데, 그러면 많이 느리다([6.4](#64-시간-어림하기)).

## 3. 5분 확인: 가짜 모델로 한 번 돌리기

모델 없이 흐름만 확인한다. 가짜 어댑터는 의미 없는 작은 행동을 내므로 성공하지 않는다.

터미널 1. 어댑터 서버를 띄운다. 가짜 어댑터는 numpy만 있으면 어느 파이썬에서든 돈다. 모델 환경이 아직 없으면 LIBERO 환경에서 띄워도 된다.

```bash
cd libero_template_kit
python serve_adapter.py --adapter adapters/fake_single.py --port 8400
# ready on 127.0.0.1:8400 이 나오면 준비된 것이다
```

터미널 2. LIBERO 환경에서 칸 하나, 과제 하나, 시작 상태 하나를 짧게 돌린다.

```bash
cd libero_template_kit
python run_cells.py --cells E1-0 --tasks 0 --init-state-ids 0 --max-steps 40 --out-dir runs/smoke
python summarize_cells.py runs/smoke --out runs/smoke/summary.csv
```

기대하는 결과:

- `run_cells.py`가 0으로 끝난다.
- `runs/smoke/episodes.jsonl`에 한 줄이 생기고, 그 줄의 `termination`이 `max_steps`, `steps`가 40이다.
- `runs/smoke/summary.csv`에 `E1-0` 한 줄이 있다(성공 0/1).

`adapters/fake_chunk.py`로 바꿔 돌리면 요청마다 행동 8개를 내는 모델의 흐름을 볼 수 있다. 이때는 `--out-dir`을 다른 폴더로 준다(모델이 다른 기록은 한 폴더에 섞이지 않는다).

- 포트를 바꾸려면 서버와 실행기 **둘 다**에 같은 `--port`를 준다(기본 8400).
- 실행기가 끝날 때마다 서버가 `connection from ... ended: connection closed after 0 of 12 bytes`를 적는다. 실행기가 연결을 닫았다는 뜻이고 오류가 아니다. 서버는 계속 떠 있으면서 다음 실행기를 받는다.
- 서버는 `Ctrl-C`로 끈다. `&`로 뒤에 띄운 서버는 `kill <프로세스 번호>`로 끈다.

## 4. 내 모델 붙이기

`adapters/template_adapter.py`를 복사해 채울 곳 넷을 채운다. 다른 파일은 고치지 않는다.

```bash
cp adapters/template_adapter.py adapters/my_model.py
```

### 4.1 채울 곳 넷

| 채울 곳 | 함수 | 넣을 것 | 어디서 가져오나 |
|---|---|---|---|
| 1. 모델 불러오기 | `__init__` | 모델과 체크포인트를 불러와 `self`에 둔다 | 자기 모델의 LIBERO 평가 코드에서 모델을 만드는 부분 |
| 2. 관측 바꾸기 | `to_model_inputs` | 화면 방향과 크기, 상태 구성, 지시문을 모델이 학습한 형식으로 바꾼다 | 평가 코드에서 관측을 모델 입력으로 만드는 부분, 학습 데이터의 전처리 |
| 3. 행동 내기 | `predict` | 모델을 돌려 LIBERO 행동 `(N, 7)`을 낸다. 정규화를 되돌리고 그리퍼 부호를 맞춘다 | 평가 코드에서 모델 출력을 `env.step`에 넣기 전까지의 부분 |
| 4. 모델 정보 | `info` | 모델 이름, 체크포인트, `uses_seed`, 결과를 바꾸는 설정 | 자기가 정한다 |

가장 확실한 길은 자기 모델의 **공식 LIBERO 평가 스크립트**를 옆에 두고, 그 스크립트가 `env.step` 앞뒤에서 하는 일을 그대로 2번과 3번에 옮기는 것이다. 채운 예는 `adapters/pi05_openpi.py`(실제 모델)와 `adapters/fake_chunk.py`(가장 짧은 꼴)에 있다.

### 4.2 어댑터가 받는 것

`act(obs, instruction, seed, episode_start)`가 요청마다 한 번 불린다. 실행기는 LIBERO가 준 값을 바꾸지 않고 넘긴다.

| 이름 | 모양, 형식 | 내용 |
|---|---|---|
| `obs["agentview_image"]` | (256, 256, 3) uint8 | 정면 화면, RGB. LIBERO가 준 그대로이고 **위아래가 뒤집혀 있다**(아래 설명) |
| `obs["robot0_eye_in_hand_image"]` | (256, 256, 3) uint8 | 손목 화면. 같은 방향 |
| `obs["robot0_eef_pos"]` | (3,) float64 | 손 끝 위치 |
| `obs["robot0_eef_quat"]` | (4,) float64 | 손 끝 자세. 쿼터니언 x, y, z, w 순서 |
| `obs["robot0_gripper_qpos"]` | (2,) float64 | 손가락 관절 위치 |
| `obs["robot0_joint_pos"]` | (7,) float64 | 팔 관절각 |
| 그 밖의 `obs` | | `robot0_joint_pos_cos`, `robot0_joint_pos_sin`, `robot0_joint_vel`, `robot0_gripper_qvel`, `robot0_proprio-state`(39) |
| `instruction` | str | 칸의 지시문. 예: `pick up the alphabet soup and place it in the basket`(소문자, 마침표 없음). 받은 그대로 쓴다. `T-new`, `N-same-2`, `N-same-3` 칸은 지시문이 다르다 |
| `seed` | int | 이 요청의 seed. 0 이상 2³¹ 미만 |
| `episode_start` | bool | 에피소드의 첫 요청이면 True |

- 쓰지 않는 관측은 무시하면 된다. 물체의 위치는 주지 않는다.
- 상태 값은 robosuite가 주는 그대로다(위치는 미터, 각은 라디안).
- 지시문은 `episodes.jsonl`에 `prompt`로 남는 글이다. 같은 줄의 `bddl_language`는 과제 파일에 적힌 글로, 기록용이고 어댑터에 주지 않는다.
- **화면 방향**: robosuite는 화면을 위아래가 뒤집힌 채로 준다(기본 설정 `IMAGE_CONVENTION = "opengl"`). 받은 그대로 보면 로봇이 아래쪽에 거꾸로 보인다. `img[::-1]`은 위아래만 바로잡은 화면이고, `img[::-1, ::-1]`은 180도 돌린 화면이라 둘은 좌우가 서로 반대다. 어느 쪽으로 학습했는지는 모델의 학습 데이터 전처리에 달렸다.
- 실행기는 지금 스텝의 관측만 준다. 지난 화면이나 지난 행동이 필요한 모델은 어댑터 안에 쌓아 두고, `episode_start`가 True일 때 비운다.

### 4.3 어댑터가 돌려주는 것

모양이 `(N, 7)`이고 N이 1 이상인 실수 배열이다. LIBERO의 행동 공간이다.

```
[위치 변화 x, y, z, 회전 변화 3개(축각), 그리퍼]     그리퍼: -1 열기, +1 닫기
```

- LIBERO의 기본 제어기(`OSC_POSE`, 변화량 제어)가 받는 값이다. 각 성분의 범위는 -1에서 1이고, 제어기가 위치는 ±1을 스텝당 5 cm로, 회전은 ±1을 0.5 rad으로 바꾼다. LIBERO 시연 데이터의 행동과 같은 공간이므로, 그 데이터로 학습한 모델은 역정규화한 출력을 그대로 돌려주면 된다.
- 실행기는 받은 행동을 바꾸거나 자르지 않고 `env.step`에 넘긴다.

- 실행기는 받은 N개를 차례로 모두 실행한 뒤 다시 묻는다. 여러 스텝을 한 번에 내는 모델은 그 가운데 **실행할 만큼만** 돌려준다. 예를 들어 10스텝을 예측하고 5스텝마다 다시 계획하는 모델은 앞의 5개만 돌려준다.
- 에피소드가 성공하거나 최대 길이에 닿으면 남은 행동은 버린다.
- 배열의 형식은 정수나 실수(`float32`, `float64` 등)여야 한다. 모델이 `bfloat16` 같은 형식으로 내면 `np.float32`로 바꿔 돌려준다.

### 4.4 seed와 `uses_seed`

같은 조건을 여러 칸에서 짝지어 비교하려고, 실행기는 요청마다 정해진 seed를 준다. seed는 과제, 시작 상태, 요청 순서로 정해지고 칸이 달라도 같다.

- 표본을 뽑는 모델(확산, 흐름 맞춤, 온도가 있는 토큰 추출)은 받은 seed로 표본 추출을 고정하고 `uses_seed`를 True로 둔다. `act`는 `(행동, 쓴 seed)`를 돌려준다. 쓴 seed가 보낸 seed와 다르면 실행기가 멈춘다.
- 표본을 뽑지 않는 모델은 `uses_seed`를 False로 두고 행동만 돌려준다.
- 틀에서는 맨 위의 `USES_SEED` 상수와 `info()`의 `uses_seed`를 같은 값으로 둔다.

### 4.5 `info`에 넣는 것

`model`(str), `checkpoint`(str), `uses_seed`(bool)는 꼭 있어야 한다. 값은 JSON으로 적을 수 있는 것(문자열, 수, 참거짓, 목록, dict)만 쓴다. 체크포인트 파일이 없는 모델은 `"none"`처럼 적는다. 화면 크기, 요청마다 돌려주는 행동 수, 코드 판처럼 **결과를 바꾸는 설정**을 더 적는다. 이 값은 `run_meta.json`과 요약에 남는다.

시각이나 프로세스 번호처럼 실행마다 바뀌는 값은 넣지 않는다. 이어 달릴 때 앞의 실행과 `info`가 다르면 실행기가 멈춘다.

서버는 여기에 어댑터 파일의 지문(`kit_adapter_sha256`)을 스스로 더한다. 그래서 **어댑터 파일을 고치면 앞의 기록과 다른 실행으로 취급된다.** 지문에는 어댑터 파일의 이름과 내용, 그리고 `serve_adapter.py`와 `wire.py`의 내용이 들어간다. 어댑터 파일의 이름만 바꿔도 다른 실행이 된다. 어댑터가 불러 쓰는 다른 파일(모델 코드, 설정)은 이 지문에 들어가지 않으므로, 그쪽의 판은 `info`에 직접 적는다.

### 4.6 틀리기 쉬운 곳

어댑터가 조용히 틀리면 오류 없이 성공률만 낮게 나온다. 아래를 자기 모델의 평가 코드와 하나씩 맞춰 본다.

- **화면 방향**: 실행기는 화면을 돌리지 않는다. 예를 들어 openpi의 LIBERO 평가 코드는 두 화면을 180도 돌려(`[::-1, ::-1]`) 쓴다. 자기 모델이 학습한 방향에 맞춘다. 어댑터가 모델에 넣기 직전의 화면을 PNG로 한 장 저장해 눈으로 보는 것이 가장 빠르다. `--check`는 가짜 화면을 주므로, [3](#3-5분-확인-가짜-모델로-한-번-돌리기)의 명령을 자기 어댑터에 `--max-steps 8`로 짧게 돌리면서 `episode_start`가 True일 때 저장한다(예: `PIL.Image.fromarray(img).save("look.png")`). 이때 `--out-dir`은 새 폴더로 준다(가짜 모델의 기록이 있는 `runs/smoke`에 돌리면 종료 코드 2로 멈춘다). 그림은 서버를 띄운 폴더에 생긴다. 다 본 뒤에는 저장하는 줄을 지운다.
- **화면 크기와 형식**: 크기를 바꾸는 방법(여백을 넣는지, 늘리는지, 자르는지, 보간법), 채널 순서, 값 범위(0~255인지 0~1인지)를 학습 때와 같게 한다.
- **해상도**: 실행기는 256×256으로만 그린다. 공식 평가가 다른 해상도로 그리는 모델은 256에서 줄여 쓰게 되는데, 이것이 처음부터 그 해상도로 그린 화면과 같지는 않다.
- **상태 구성**: 어떤 값을 어떤 순서로 넣는지, 자세가 쿼터니언인지 축각인지, 정규화 통계가 무엇인지.
- **지시문**: 대소문자, 마침표, 프롬프트 틀.
- **행동 역정규화**: 모델이 정규화된 행동을 내면 학습 데이터의 통계로 되돌린다. 체크포인트가 과제 묶음마다 다른 통계를 쓴다면 LIBERO-Object의 것을 쓴다.
- **그리퍼 부호와 범위**: LIBERO는 -1이 열기, +1이 닫기다.
- **묶음 길이**: 몇 개를 실행하고 다시 물을지.
- **`episode_start`**: 기억을 비우지 않으면 앞 에피소드의 화면이나 행동이 새 에피소드에 섞인다.

### 4.7 확인하고 띄우기

모델의 환경에서 돌린다. 이 환경에는 numpy만 더 있으면 된다(Python 3.8 이상).

```bash
python serve_adapter.py --adapter adapters/my_model.py --check
```

`--check`는 모델을 불러오고 가짜 관측으로 `act`를 불러 본 뒤 끝난다. 맞으면 이런 꼴의 줄이 나온다(가짜 어댑터 `fake_single.py`의 출력).

```
check ok: 1 actions per request, dtype float64, act() took 0.2 ms, seed check passed (the same seed gave the same actions twice); info {"model": "fake_single", "checkpoint": "none", "uses_seed": true, "actions_per_request": 1, "kit_adapter_sha256": "fbd0…d634"}
```

가짜 관측은 모양만 맞는 값이라, 이 확인은 모양과 형식만 본다. 전처리가 맞는지는 [5](#5-기준-칸e1-0부터-확인)에서 본다.

`uses_seed`가 True이면 같은 seed로 `act`를 두 번 불러 두 행동이 완전히 같은지도 본다. 다르면 seed가 표본 추출을 고정하지 못한 것이다. 고정할 수 없는 모델은 `uses_seed`를 False로 둔다.

채우지 않은 곳이 있으면 그 이름(`채울 곳 2 (관측 바꾸기)` 등)이 오류에 나온다. 통과하면 서버를 띄운다.

```bash
python serve_adapter.py --adapter adapters/my_model.py --port 8400
```

- 서버는 모델을 다 불러온 뒤에 `ready on 127.0.0.1:8400`을 적는다.
- 서버는 같은 기계의 접속만 받는다(`127.0.0.1`). 인증이 없으므로 `--host`로 밖에 여는 것은 믿을 수 있는 망에서만 한다.
- 폴더 밖에서 띄우려면 `python /path/to/libero_template_kit/serve_adapter.py --adapter /path/to/my_model.py`처럼 경로를 준다.

## 5. 기준 칸(E1-0)부터 확인

**다른 칸을 돌리기 전에 기준 칸부터 돌린다.** E1-0은 원래의 LIBERO-Object이므로, 여기서 나온 성공률을 그 모델의 공개된 LIBERO-Object 성공률과 나란히 볼 수 있다.

먼저 조금만 돌려 본다(과제 10개 × 시작 상태 5개 = 50회).

```bash
python run_cells.py --cells E1-0 --init-state-ids 0,1,2,3,4 --out-dir runs/my_model_check
python summarize_cells.py runs/my_model_check --out runs/my_model_check/summary.csv
```

성공률이 공개 값보다 뚜렷이 낮으면 모델보다 **어댑터의 전처리**를 먼저 의심한다. [4.6](#46-틀리기-쉬운-곳)의 항목을 다시 본다. 그 밖에 볼 곳:

- 체크포인트가 LIBERO-Object용인가.
- 공식 평가의 대기 스텝과 최대 길이가 이 실행기의 값(10, E1-0은 280)과 같은가. 다르면 그 차이를 결과와 함께 적어 둔다. 실행기의 값은 모든 모델에서 같게 두려고 고정했다.
- `summary_by_task.csv`에서 특정 과제만 0에 가까운가. 그렇다면 그 과제의 화면과 지시문을 본다.

얼마나 달라야 문제인지는 이 문서가 정하지 않는다. 참고로 `summary.csv`에는 성공률의 95% 구간(`wilson_lo`, `wilson_hi`)이 있다. 50회로는 구간이 넓고, 공개 값도 유한한 시행에서 나온 값이다.

어댑터를 고친 뒤에는 **새 `--out-dir`에 처음부터 다시 돌린다.** 고치기 전의 기록이 있는 폴더에는 실행기가 이어 쓰지 않는다(종료 코드 2).

전처리가 맞다고 판단되면 E1-0을 포함해 전체를 돌린다([6](#6-본-실행)). 확인용 폴더(`runs/my_model_check`)는 본 실행 폴더와 따로 둔다.

## 6. 본 실행

### 6.1 전체 칸

```bash
python run_cells.py --cells single --out-dir runs/my_model
```

`single`은 위 표의 20칸이다. 칸 이름을 쉼표로 이어 일부만 돌릴 수도 있다(`--cells E1-0,P-yaw-90`). `--tasks`로 과제를 고르면 그 과제가 없는 칸은 알림 없이 건너뛴다(`A-design`에는 과제 2만 있다).

한 모델의 결과는 한 `--out-dir`에 모은다. 실행 폴더에는 두 파일이 생긴다.

- `episodes.jsonl`: 에피소드마다 한 줄
- `run_meta.json`: 설정, 어댑터의 `info`, 렌더러와 GPU, 패키지 판

### 6.2 이어 가기

같은 명령을 다시 돌리면 끝난 에피소드는 건너뛰고 남은 것부터 돈다. 중간에 죽었거나 직접 멈췄을 때 그대로 다시 돌리면 된다. 남은 것이 없으면 에피소드 줄을 적지 않고 0으로 끝난다.

- 어댑터가 실패한 순간에 돌던 에피소드는 기록되지 않는다. 다시 돌릴 때 처음부터 돈다.
- 설정, 어댑터의 `info`(어댑터 파일의 지문 포함), 렌더러, GPU가 앞의 기록과 다르면 실행기가 섞지 않고 멈춘다(종료 코드 2). 다른 `--out-dir`을 쓴다.
- 한 실행 폴더에는 실행기 하나만 쓴다. 같은 폴더에 다른 실행기가 쓰고 있으면 뒤에 띄운 쪽이 종료 코드 2로 멈춘다.
- 정해진 시각에 멈추게 하려면 `--stop-after-unix $(date -d '+8 hours' +%s)`를 준다. 그 시각이 지나면 다음 에피소드를 시작하지 않고 종료 코드 10으로 끝난다.

### 6.3 나눠 돌리기

`--shard i/K`는 과제 번호를 K로 나눈 나머지가 i인 과제만 돌리고 `<out-dir>/p<i>/`에 쓴다. 조각마다 어댑터 서버가 하나씩 있어야 한다(서버는 접속을 한 번에 하나만 받는다). 서버마다 모델을 하나씩 올리므로 GPU 메모리가 K배 든다.

터미널 1, 모델의 환경. 서버 둘을 띄우고 둘 다 `ready on`을 적을 때까지 기다린다.

```bash
python serve_adapter.py --adapter adapters/my_model.py --port 8400 &
python serve_adapter.py --adapter adapters/my_model.py --port 8401 &
```

터미널 2, LIBERO 환경. 실행기 둘을 띄우고 끝나기를 기다린다.

```bash
python run_cells.py --cells single --out-dir runs/my_model --shard 0/2 --port 8400 &
python run_cells.py --cells single --out-dir runs/my_model --shard 1/2 --port 8401 &
wait
```

- 서버가 준비되기 전에 실행기를 띄우면 연결하지 못하고 종료 코드 3으로 끝난다.
- 서버는 실행기가 끝나도 스스로 꺼지지 않는다. 다 끝난 뒤 터미널 1에서 `kill %1 %2`로 끈다.
- 한 터미널에서 모두 띄울 때는 `wait`에 실행기의 프로세스 번호를 준다(`wait $R0 $R1`). 그냥 `wait`는 서버까지 기다려서 끝나지 않는다.

요약은 `runs/my_model`을 그대로 주면 조각을 모두 읽는다.

### 6.4 시간 어림하기

`episodes.jsonl`의 `wall_s`(에피소드에 걸린 초)와 `steps`로 스텝당 시간을 낸다. `wall_s`에는 장면을 다시 놓는 시간과 대기 10스텝이 들어 있으므로, 짧게 끝난 에피소드가 아니라 길게 간 에피소드로 잰다. [5](#5-기준-칸e1-0부터-확인)의 50회에서 재면 된다. 전체는 9,271회이고, 실패한 에피소드는 최대 길이(280스텝, `N-same-2`는 560, `N-same-3`은 840)를 다 쓴다. 모두 더하면 많아야 3,012,240스텝이다.

```
가장 길 때 ≈ 3,012,240 × (스텝당 초) ÷ (조각 수)
```

성공률이 높을수록 짧아진다. 참고로 우리가 π0.5로 잰 값은 이렇다(5스텝마다 다시 계획).

| 기계 | 렌더러 | 5스텝에 걸린 시간 |
|---|---|---|
| RTX 5070 | NVIDIA EGL | 0.26초 |
| B200 서버 | llvmpipe(CPU), 조각 하나 | 0.63초 |
| B200 서버 | llvmpipe(CPU), 조각 다섯을 함께 | 조각마다 0.75초 |

CPU 렌더링에서는 스텝당 89 ms 가운데 74 ms가 렌더링이었다. GPU로 그릴 수 있으면 그렇게 한다.

### 6.5 실행기의 옵션

| 옵션 | 기본 | 뜻 |
|---|---|---|
| `--cells` | 필수 | `single`(20칸) 또는 쉼표로 이은 칸 이름 |
| `--out-dir` | 필수 | 실행 폴더 |
| `--port`, `--host` | 8400, 127.0.0.1 | 어댑터 서버 |
| `--tasks` | 모두 | 쉼표로 이은 과제 번호(0~9) |
| `--init-state-ids` | 쓸 수 있는 것 모두 | 쉼표로 이은 시작 상태 번호(0~49) |
| `--shard i/K` | 없음 | 과제 번호를 K로 나눈 나머지가 i인 과제만 |
| `--stop-after-unix` | 없음 | 이 시각(유닉스 초)이 지나면 다음 에피소드를 시작하지 않음 |
| `--timeout-s` | 600 | 어댑터의 답을 기다리는 초 |
| `--max-steps` | 280 | 넣어야 할 물체 하나마다의 최대 길이. 본 실행에서는 바꾸지 않는다(짧은 확인에만 쓴다). 대기와 더해 시뮬레이터의 한도 1000스텝을 넘으면 시작하지 않는다 |

종료 코드: 0 끝남, 10 `--stop-after-unix`로 멈춤, 1 설정 파일이 없거나 `--max-steps`가 시뮬레이터의 한도를 넘음, 2 앞의 기록과 설정이 다르거나 폴더가 쓰이는 중, 3 어댑터 실패, 4 칸 파일이 다름.

### 6.6 2026-12-27 전에 돌린 폴더 이어 쓰기

그 폴더에 옛 기준으로 돌린 `N-same-2`나 `N-same-3`의 기록이 있으면, 실행기는 종료 코드 4로, 요약은 종료 코드 1로 멈춘다. 두 기준의 기록이 섞이지 않게 막는 것이다. 옛 기록을 따로 옮기고 이 두 칸만 다시 돌린다.

```bash
D=runs/my_model         # 나눠 돌렸으면 runs/my_model/p0, p1, ... 마다 아래 두 줄을 한다
mv $D/episodes.jsonl $D/episodes.old-rule.jsonl
grep -v '"cell": "N-same-' $D/episodes.old-rule.jsonl > $D/episodes.jsonl

python run_cells.py --cells N-same-2,N-same-3 --out-dir runs/my_model
```

어댑터 파일과 기계가 그때와 같아야 같은 폴더에 이어진다.

## 7. 요약 읽기와 결과 넘기기

```bash
python summarize_cells.py runs/my_model --out runs/my_model/summary.csv
```

`summary.csv`(칸마다 한 줄)와 `summary_by_task.csv`(칸과 과제마다 한 줄)가 생긴다.

| 열 | 뜻 |
|---|---|
| `model`, `checkpoint` | 어댑터의 `info` |
| `renderer`, `gpu` | 화면을 그린 렌더러와, 그 기계에 달린 GPU의 이름. 실제로 무엇이 그렸는지는 `renderer`를 본다(`gpu`는 달려 있기만 해도 적힌다) |
| `cell`, `n_tasks` | 칸, 과제 수 |
| `trials`, `success`, `rate` | 시행 수, 성공 수, 성공률 |
| `wilson_lo`, `wilson_hi` | 성공률의 Wilson 95% 구간 |
| `excluded_unusable` | 집계에서 뺀 수(쓸 수 없는 시작 상태) |
| `fail_other_object` | 실패 가운데 다른 물체를 바구니에 넣었거나 다른 물체만 움직인 수 |
| `fail_no_grasp` | 실패 가운데 처음과 끝의 수평 자리가 2 cm 이상 달라진 물체가 바구니 말고 없는 수. 들었다가 제자리에 떨어뜨린 것도 여기에 든다 |
| `fail_dropped` | 실패 가운데 대상의 자리가 달라졌지만 바구니에 넣지 못한 수(다른 물체를 넣지는 않음). 대상을 옮기다가 든 채로 최대 길이에서 끝난 것도 여기에 든다 |
| `fail_partial` | 실패 가운데 여러 대상을 일부만 넣은 수(`N-same-2`, `N-same-3`). 다른 물체도 넣었으면 `fail_other_object`로 센다 |
| `fail_timeout` | 실패 가운데 최대 길이까지 간 수(위 넷과 겹쳐 센다) |
| `fail_env_error` | 실패 가운데 시뮬레이터 오류로 끝난 수. 다른 실패 열에는 세지 않는다 |
| `one_or_more_in` | 대상이 하나라도 바구니에 들어간 적이 있는 수. 대상이 하나인 칸에서는 `success`와 같다 |
| `planned`, `complete` | 그 칸에서 돌려야 할 수, 모두 돌았는지 |
| `baseline_success` | 그 칸에서 돌린 것과 같은 과제·시작 상태 번호·반복에서 E1-0이 성공한 수 |
| `retention` | 유지율. `success` ÷ `baseline_success`. 두 칸을 같은 번호의 에피소드끼리 견주므로, `A-design`(과제 2만)처럼 일부 과제나 시작 상태만 있는 칸도 공정하다. 같은 번호의 E1-0 에피소드가 하나라도 빠져 있으면 비어 있다. `AN-Obj`와 `AN-Pos`는 LIBERO-PRO의 시작 상태라 번호만 같고 물체의 처음 자리는 E1-0과 다르다 |
| `retention_note` | `retention`을 내지 못했을 때의 이유 |

- `complete`가 False인 칸은 아직 다 돌지 않은 것이다.
- 시뮬레이터 오류로 끝난 에피소드는 실패로 센다. 시행 수에서 빼면, 거친 행동으로 시뮬레이터를 멈추게 하는 모델의 성공률이 높아지기 때문이다. `fail_env_error`가 0이 아닌 칸은 성공률과 함께 그 수를 적는다.
- 설정, 어댑터의 `info`, 렌더러, GPU가 다른 실행 폴더를 함께 주면 섞지 않고 멈춘다(종료 코드 1). 모델마다 따로 요약한다.

`episodes.jsonl`의 줄에서 자주 보는 항목:

| 항목 | 뜻 |
|---|---|
| `cell`, `task`, `init_idx` | 칸, 과제 번호, 시작 상태 번호 |
| `success`, `termination` | 성공 여부와 끝난 이유(`success`, `max_steps`, `env_exception: ...`) |
| `steps`, `step_limit`, `chunks` | 어댑터의 행동을 실행한 스텝 수, 그 에피소드의 최대 길이, 어댑터에 물은 횟수 |
| `actions_per_request` | 한 번에 받은 행동 수의 [최소, 최대] |
| `prompt` | 어댑터에 준 지시문 |
| `moved`, `in_basket` | 처음과 끝의 수평 자리가 2 cm 이상 달라진 물체, 끝에 바구니 안에 있던 물체 |
| `first_in_basket` | 넣어야 할 물체마다 바구니에 처음 들어간 스텝. 들어간 적이 없으면 `null` |
| `wall_s` | 에피소드에 걸린 초 |

**넘길 것**

- 실행 폴더 전체(`episodes.jsonl`, `run_meta.json`. 나눠 돌렸으면 `p0/`, `p1/`, ...)
- `summary.csv`, `summary_by_task.csv`
- 어댑터 파일
- E1-0과 나란히 본 공개 성공률과 그 출처

## 8. 주의할 점

- **한 모델의 모든 칸과 기준 칸은 같은 기계, 같은 렌더러에서 돌린다.** 칸의 성공률은 그 모델의 E1-0과 견주는 값이다. 실행기는 한 폴더에 다른 렌더러나 GPU의 기록이 섞이는 것을 막는다.
- **기계나 렌더러가 다른 결과는 집계 값(성공률)만 견준다.** 에피소드 하나하나는 맞춰 볼 수 없다. 우리가 π0.5로 같은 50회를 세 조건에서 돌렸을 때 성공 수는 49, 48, 48로 비슷했지만, 스텝 수가 같은 에피소드는 짝마다 50회 중 3~11회뿐이었다.
- **모델끼리의 비교는 각 모델의 E1-0을 함께 본다.** 모델마다 체크포인트와 학습 데이터가 다르다.
- **지시문은 받은 대로 쓴다.** `T-new`, `N-same-2`, `N-same-3` 칸은 지시문이 바뀐다.
- **칸 파일과 실행기를 고치지 않는다.** 고치면 `verify_cells.py`가 알리고, 실행기는 칸 파일이 다르면 에피소드를 돌리지 않는다(종료 코드 4). 고쳐야 할 것이 보이면 알려 달라.
- **조합 칸은 아직 없다.** `--cells all`은 받지 않는다.

## 9. 예시: π0.5 어댑터

`adapters/pi05_openpi.py`는 π0.5(`pi05_libero`)를 붙인 예다. 다른 모델을 돌릴 때는 필요 없고, 지워도 나머지는 돈다.

이 어댑터는 따로 띄운 openpi 정책 서버에 관측을 보낸다. 하는 일은 이렇다.

- 두 화면을 180도 돌리고, 여백을 넣어 224×224로 줄인다.
- 상태를 손 끝 위치 3 + 손 끝 자세의 축각 3 + 손가락 관절 2로 만든다.
- 서버가 낸 10스텝 가운데 앞의 5개를 돌려준다.

요청마다 seed를 받아 쓰고 쓴 seed를 답하는 서버가 있어야 한다. 공개된 openpi 서버는 그 답을 하지 않으므로 이 어댑터와 그대로는 맞지 않는다. 이 예시는 **전처리와 후처리를 어떻게 옮기는지 보는 용도**로 읽는다.

**어디까지 확인했는가**

- 확인함: 모델을 싣지 않은 가짜 정책 서버에 옛 실행기와 이 폴더를 각각 붙여 같은 12회(3칸 × 2과제 × 2시작 상태)를 돌렸다. 모델에 보내는 요청 672개가 바이트 단위로 같았고, 에피소드 기록도 같았다. 화면, 상태, 지시문, seed와 받은 행동을 실행하는 방식이 옛 실행기와 같다는 뜻이다. CPU 렌더링으로 했다.
- 확인하지 않음: 실제 π0.5 추론을 거친 결과가 옛 기록과 같은지는 돌려 보지 않았다(GPU가 필요한 확인이라 미뤘다). 새 실행기를 GPU 렌더링(NVIDIA EGL)으로 돌려 본 적도 없다. 아래 확인은 모두 CPU 렌더링이다.
- 성공해서 끝나는 경로: 위 12회는 가짜 행동이라 모두 최대 길이에서 끝났다. 그래서 물체 위치를 아는 집어 옮기기 스크립트(`oracle.py`)의 행동을 기록해 그대로 재생하는 어댑터로 돌렸다. `E1-0`의 과제 0과 3은 LIBERO가 처음 성공을 알린 스텝(둘 다 121)에서 `success`로 끝났다(2026-12-09).
- 여러 물체를 모두 넣는 경로(2026-12-27): 같은 방법으로 `N-same-2`의 과제 1에서 둘 중 하나만 집으면 최대 길이 560스텝까지 가서 실패로, 둘 다 집으면 둘째가 들어간 285스텝에서 `success`로 끝났다. `N-same-3`의 과제 8에서 셋을 집으면 셋째가 들어간 461스텝에서 `success`로 끝났다.
- 모든 칸(2026-12-09, GitHub에서 받은 사본): 20칸의 칸·과제 191쌍 가운데 쓸 수 있는 시작 상태가 있는 190쌍을 가짜 모델로 20스텝씩 돌렸다. 모두 열렸고 시뮬레이터 오류는 없었다. `P-z-low`의 과제 5는 쓸 수 있는 시작 상태가 없어 실행기가 건너뛴다.
- 처음부터 따라 하기(2026-12-09): 이 프로젝트를 모르는 사람의 자리에서, 빈 폴더에서 시작해 이 저장소와 이 문서만으로 2절부터 7절까지 따라 했다(LIBERO 받기, 새 Python 3.8 환경과 `pip install`, 자기 어댑터 하나, 기준 칸 2회, 19칸 짧은 실행, 요약). 실행기와 칸 파일은 고치지 않았다.

## 10. 문제 해결

| 증상 | 볼 곳 |
|---|---|
| `ModuleNotFoundError: No module named 'libero'` | LIBERO 환경의 파이썬인가, `PYTHONPATH`에 LIBERO 폴더가 있는가([2.1](#21-libero-환경)) |
| `LIBERO 설정 파일이 없다` | `python libero_config.py`를 먼저 돌린다 |
| 실행기가 종료 코드 2로 멈춤 | 그 `--out-dir`에 다른 설정, 다른 어댑터 `info`(어댑터 파일을 고친 경우 포함), 다른 렌더러나 GPU의 기록이 있다. 다른 폴더를 쓴다. 또는 같은 폴더에 다른 실행기가 쓰고 있다 |
| 실행기가 종료 코드 3으로 멈춤 | 어댑터가 실패했다. stderr의 글과 서버 쪽 출력을 본다. 흔한 원인: 서버가 안 떠 있음, 포트가 다름, 행동 모양이 `(N, 7)`이 아님, 쓴 seed를 돌려주지 않음, 답이 `--timeout-s`(기본 600초)보다 늦음 |
| 실행기가 종료 코드 4로 멈춤 | 2026-12-27 전에 돌린 `N-same` 기록이 폴더에 있으면 [6.6](#66-2026-12-27-전에-돌린-폴더-이어-쓰기). 그 밖에는 칸 파일이 바뀐 것이다. `python verify_cells.py`로 확인하고 폴더를 다시 받는다 |
| 성공률이 0에 가까움 | [4.6](#46-틀리기-쉬운-곳)과 [5](#5-기준-칸e1-0부터-확인) |
| 예상보다 많이 느림 | `run_meta.json`의 `machine.renderer`가 `llvmpipe`인지 본다([2.3](#23-렌더링)) |
| EGL 오류로 환경이 서지 않음 | `MUJOCO_EGL_DEVICE_ID`를 바꿔 본다. GPU 드라이버의 EGL이 그 환경에 있는지 본다 |
| 서버가 `Address already in use` | 다른 `--port`를 쓴다. 실행기에도 같은 `--port`를 준다 |
| `To setup, run: python .../setup_macros.py`, `No OpenGL_accelerate module loaded` | robosuite와 PyOpenGL이 내는 안내다. 그대로 두어도 된다 |
| 실행기 둘이 한 서버에 붙지 않음 | 서버는 접속을 한 번에 하나만 받는다. 서버를 조각 수만큼 띄운다([6.3](#63-나눠-돌리기)) |

## 11. 파일 목록

| 파일 | 내용 |
|---|---|
| `README.md` | 이 문서 |
| `SOURCES.md`, `licenses/` | 다른 곳에서 온 파일과 라이선스, 원 라이선스 글 |
| `run_cells.py`, `episode_loop.py` | 실행기와 에피소드 규칙 |
| `serve_adapter.py`, `wire.py` | 어댑터 서버와 두 프로세스 사이의 전송 형식 |
| `adapters/template_adapter.py` | **복사해서 채우는 틀** |
| `adapters/fake_single.py`, `adapters/fake_chunk.py` | 가짜 모델(행동 하나, 행동 여덟) |
| `adapters/pi05_openpi.py` | π0.5 예시 |
| `summarize_cells.py` | 요약 CSV |
| `verify_cells.py`, `MANIFEST.sha256` | 무결성 확인과 파일 지문 목록 |
| `libero_config.py` | LIBERO 설정 파일 쓰기 |
| `requirements-libero.txt` | LIBERO 환경의 패키지 |
| `built/` | 만들어 둔 20칸. 칸과 과제마다 `task.bddl`, `init.npy`, `report.json` |
| `assets_gen/`, `external/` | 칸이 쓰는 물체 파일(색을 바꾼 것, LIBERO-PRO에서 온 것) |
| `template_cells.py`, `build_cells.py`, `cell_text.py`, `scene_build.py`, `bddl_ops.py`, `hue.py`, `objects_reg.py`, `oracle.py`, `safe_pickle.py`, `fetch_libero_pro.py` | 칸의 정의와 칸을 만든 코드. 실행에는 일부만 쓰이고, 칸을 다시 만들 필요는 없다 |
| `make_bundle.sh` | 이 폴더를 묶음 파일 하나로 만든다(넘기는 쪽이 쓴다) |
| `tests/` | 시험 |

코드의 설명글에 나오는 `contracts/...`, `data-model.md`, `research` 같은 이름은 우리 저장소의 설계 문서이고 이 폴더에는 없다. 쓰는 데 필요한 내용은 이 문서에 옮겨 적었다.
