# 다른 곳에서 온 파일과 라이선스

이 폴더는 공개 GitHub 저장소(<https://github.com/meang123/libero_templete>)에 올라가 있다. 라이선스는 2026-12-09에 원 저장소의 글로 확인한 것을 적었고, 확인하지 못한 것은 그렇다고 적었다. 원 라이선스 글은 `licenses/`에 그대로 넣었다.

물체 파일(`assets_gen/`, `external/libero_pro/assets/`)은 아래 'LIBERO' 절의 이유로 비상업 용도로만 쓰기를 권한다.

## LIBERO

- 출처: <https://github.com/Lifelong-Robot-Learning/LIBERO>, 커밋 `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`
- 라이선스: MIT (저장소의 `LICENSE` 파일, GitHub의 라이선스 표시)
- 이 폴더에서 LIBERO에 바탕을 둔 것:
  - `built/<칸>/<과제>/task.bddl`: LIBERO-Object의 공식 과제 파일을 칸마다 고친 것
  - `built/<칸>/<과제>/init.npy`: LIBERO-Object의 공식 시작 상태에서 만든 것
  - `assets_gen/`: LIBERO의 물체 파일(`stable_hope_objects`)에서 색상만 바꿔 만든 것(`A-color-1`, `A-color-2` 칸)
- LIBERO 자체는 이 폴더에 들어 있지 않다. 받는 쪽이 따로 받는다(README 2.1).
- LIBERO의 README는 코드를 MIT, 데이터셋을 CC BY 4.0으로 적고, 물체 파일의 조건은 따로 적지 않는다.
- 물체 파일의 폴더 이름 `stable_hope_objects`와 같은 이름의 HOPE 데이터셋(<https://github.com/swtyree/hope-dataset>, NVIDIA)은 CC BY-NC-SA 4.0(출처 표시, 비상업, 동일 조건)이라고 밝힌다(그 저장소 README의 License 절). LIBERO의 물체 파일이 그 데이터셋에서 만들어졌는지는 직접 확인하지 못했다. 그래서 이 폴더의 물체 파일은 비상업 용도로만 쓰고, 고쳐서 다시 나눌 때는 같은 조건을 붙이는 쪽이 안전하다.
- `stable_scanned_objects`(바구니)의 원 출처와 조건은 확인하지 않았다.

## LIBERO-PRO

- 출처: <https://github.com/Zxy-MLlab/LIBERO-PRO>, 커밋 `eafdb809426b13153aa1e4c42d6601844217dfec`
  - 라이선스: MIT (저장소의 `LICENSE` 파일, GitHub의 라이선스 표시)
- 출처: Hugging Face 데이터셋 `zhouxueyang/LIBERO-Pro`, 리비전 `c86fc3b8293185a6f373677018ff3e37f8391602`
  - 라이선스: CC BY 4.0 (데이터셋 카드의 표시)
- 이 폴더에서 LIBERO-PRO에서 온 것:
  - `external/libero_pro/`: 과제 파일, 시작 상태, 물체 파일. 받은 그대로이고, 파일마다의 출처와 sha256은 `external/libero_pro/manifest.json`에 있다
  - `built/AN-Obj/`, `built/AN-Pos/`: 위 파일로 세운 칸
- `P-xy-1`, `P-xy-2`, `P-xy-3` 칸은 LIBERO-PRO의 이동 파일과 같은 방향과 거리(7, 14, 21 cm)를 쓰지만, 파일은 LIBERO의 공식 시작 상태에서 우리가 만들었다.

## 우리 코드

- `template_cells.py`, `build_cells.py`, `cell_text.py`, `scene_build.py`, `bddl_ops.py`, `hue.py`, `objects_reg.py`, `oracle.py`, `safe_pickle.py`, `fetch_libero_pro.py`: 칸을 만든 코드다. 우리 저장소의 `first_measure/m9_template`에서 바이트 그대로 복사했다.
- 그 밖의 파이썬 파일, `make_bundle.sh`, `tests/`: 이 폴더를 위해 새로 썼다. 실행기의 에피소드 규칙과 요약 계산은 우리 저장소의 옛 실행기와 요약 코드에서 옮겼다.
- 우리가 쓴 코드에 붙일 라이선스는 아직 정하지 않았다.

## 예시 어댑터 `adapters/pi05_openpi.py`

- 전처리는 openpi의 LIBERO 예제(<https://github.com/Physical-Intelligence/openpi>, `examples/libero/main.py`)가 하는 일을 따른다. openpi의 라이선스는 Apache-2.0이다(저장소의 `LICENSE` 파일).
- `_quat2axisangle` 함수는 robosuite(<https://github.com/ARISE-Initiative/robosuite>)의 것을 openpi 예제가 복사해 둔 것이다. robosuite의 라이선스는 MIT다(저장소의 `LICENSE` 파일).
- openpi와 π0.5의 체크포인트는 이 폴더에 들어 있지 않다.

## 패키지

`requirements-libero.txt`의 패키지는 받는 쪽이 설치한다. 이 폴더에 들어 있지 않으며, 각 패키지의 라이선스는 확인하지 않았다.

## 라이선스 글

| 파일 | 대상 |
|---|---|
| `licenses/LIBERO-LICENSE.txt` | LIBERO (MIT) |
| `licenses/LIBERO-PRO-LICENSE.txt` | LIBERO-PRO의 코드 (MIT) |
| `licenses/robosuite-LICENSE.txt` | robosuite (MIT) |
| `licenses/openpi-LICENSE.txt` | openpi (Apache-2.0) |

CC BY 4.0은 <https://creativecommons.org/licenses/by/4.0/legalcode>, CC BY-NC-SA 4.0은 <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>에 있다.
