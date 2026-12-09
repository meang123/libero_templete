"""어댑터 틀: 이 파일을 복사해 채울 곳 넷을 채우면 자기 모델이 실행기에 붙는다 (설명은 README.md 4절).

    채울 곳 1 (모델 불러오기)  __init__        모델과 체크포인트를 불러온다
    채울 곳 2 (관측 바꾸기)    to_model_inputs  실행기가 준 원본 관측과 지시문을 모델 입력으로 바꾼다
    채울 곳 3 (행동 내기)      predict          모델 입력에서 LIBERO 행동 (N, 7)을 낸다
    채울 곳 4 (모델 정보)      info             모델 이름, 체크포인트, uses_seed와 설정을 밝힌다

채운 뒤 모델의 환경에서 확인하고 띄운다:
    python serve_adapter.py --adapter adapters/my_model.py --check
    python serve_adapter.py --adapter adapters/my_model.py --port 8400
--check는 uses_seed가 True이면 같은 관측과 같은 seed로 act()를 두 번 부르고, 두 행동이 모양·dtype·바이트까지 같아야 통과한다.

act()가 받는 것 (실행기가 LIBERO에서 받은 그대로, 바꾸지 않음):
    obs["agentview_image"]           (256, 256, 3) uint8  정면 화면. LIBERO가 그린 방향 그대로(돌리지 않음)
    obs["robot0_eye_in_hand_image"]  (256, 256, 3) uint8  손목 화면. 같은 방향
    obs["robot0_eef_pos"]            (3,) float64         손 끝 위치
    obs["robot0_eef_quat"]           (4,) float64         손 끝 자세, 쿼터니언 x, y, z, w 순서
    obs["robot0_gripper_qpos"]       (2,) float64         손가락 관절 위치
    obs["robot0_joint_pos"]          (7,) float64         팔 관절각. 이 밖에 robot0_joint_pos_cos, robot0_joint_pos_sin,
                                                          robot0_joint_vel, robot0_gripper_qvel, robot0_proprio-state(39)
    instruction    칸의 지시문(str). 받은 그대로 쓴다(새 종류 물체 칸은 지시문이 다르다)
    seed           이 요청의 seed. 0 이상 2**31 미만의 정수
    episode_start  에피소드의 첫 요청이면 True. 지난 화면, 남은 행동 같은 내부 기억을 여기서 비운다
쓰지 않는 관측(손목 화면, 상태)은 무시하면 된다. 물체의 위치는 주지 않는다.

act()가 돌려주는 것: 모양이 (N, 7)이고 N >= 1인 실수 배열. LIBERO 행동 공간이다.
    [위치 변화 x, y, z, 회전 변화 3(축각), 그리퍼(-1 열기, +1 닫기)], 각 성분은 대략 -1에서 1
    실행기는 받은 N개를 차례로 모두 실행한 뒤 다시 묻는다(에피소드가 성공하거나 최대 스텝에 닿으면 남은 것은 버린다).
    uses_seed가 True이면 (actions, 쓴 seed) 쌍을 돌려준다. 실행기는 쓴 seed가 보낸 seed와 다르면 멈춘다.

흔히 틀리는 곳. 각 항목은 자기 모델의 공식 LIBERO 평가 코드와 학습 전처리에서 확인한다:
    - 화면 방향: 실행기는 LIBERO가 준 화면을 돌리지 않고 준다. 예를 들어 openpi의 LIBERO 평가 코드는 두 화면을
      [::-1, ::-1](180도)로 돌려 쓴다. 자기 모델이 학습한 화면과 같은 방향으로 맞춘다
    - 화면 크기: 크기를 바꾸는 방법(여백을 넣는지, 늘리는지, 보간법)을 학습 때와 같게 한다
    - 상태 구성: 어떤 값을 어떤 순서로 넣는지, 쿼터니언인지 축각인지, 관절인지 손 끝인지
    - 그리퍼 부호와 크기: LIBERO는 -1이 열기, +1이 닫기다
    - 행동 역정규화: 모델이 정규화된 행동을 낸다면 학습 데이터의 통계로 되돌린 뒤 돌려준다
    - 묶음 길이: 모델이 여러 스텝을 한 번에 내면 그 가운데 몇 개를 실행하고 다시 물을지 정해 그만큼만 돌려준다
    - episode_start: 기억을 비우지 않으면 앞 에피소드의 화면이나 행동이 새 에피소드에 섞인다
    - seed: 표본을 뽑는 모델(확산, 흐름, 온도)은 받은 seed로 표본 추출을 고정하고 uses_seed를 True로 둔다.
      표본을 뽑지 않는 모델은 False로 둔다
"""

import numpy as np

USES_SEED = True  # 채울 곳 4와 함께 정한다: predict가 seed로 표본 추출을 고정하면 True, 아니면 False


class Adapter:
    def __init__(self):
        # 채울 곳 1 (모델 불러오기): 모델과 체크포인트를 불러와 self에 둔다. 설정은 환경 변수나 이 파일의 상수로 받는다.
        # 서버는 이 일이 끝난 뒤에 포트를 연다.
        raise NotImplementedError("채울 곳 1 (모델 불러오기): load the model and its checkpoint in __init__")

    def info(self):
        # 채울 곳 4 (모델 정보): JSON 값만 담은 dict. 필수: model(str), checkpoint(str), uses_seed(bool).
        # 화면 크기, 요청마다 돌려주는 행동 수, 코드 판, 결정성 설정처럼 결과를 바꾸는 것을 더 적는다.
        # 실행마다 바뀌는 값(시각, 프로세스 번호)은 넣지 않는다: 이어 달릴 때 앞의 실행과 다르면 실행기가 멈춘다.
        raise NotImplementedError("채울 곳 4 (모델 정보): return {'model': ..., 'checkpoint': ..., "
                                  "'uses_seed': USES_SEED, ...}")

    def act(self, obs, instruction, seed, episode_start):
        inputs = self.to_model_inputs(obs, instruction, episode_start)
        actions = np.asarray(self.predict(inputs, seed))
        return (actions, seed) if USES_SEED else actions

    def to_model_inputs(self, obs, instruction, episode_start):
        # 채울 곳 2 (관측 바꾸기): 화면 방향과 크기, 상태 구성, 지시문을 모델이 학습한 형식으로 바꾼다.
        # episode_start가 True이면 쌓아 둔 기억(지난 화면, 남은 행동)을 먼저 비운다.
        raise NotImplementedError("채울 곳 2 (관측 바꾸기): turn the raw LIBERO observation into the model's input")

    def predict(self, inputs, seed):
        # 채울 곳 3 (행동 내기): 모델을 돌려 (N, 7) 행동을 낸다. 정규화를 되돌리고, 그리퍼 부호를 맞추고,
        # 실행할 만큼만 돌려준다. USES_SEED가 True이면 seed로 표본 추출을 고정한다.
        raise NotImplementedError("채울 곳 3 (행동 내기): run the model and return LIBERO actions of shape (N, 7)")
