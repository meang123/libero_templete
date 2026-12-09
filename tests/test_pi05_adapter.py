"""adapters/pi05_openpi.py with a fake openpi client: the request is the one the 003 runner's episode loop sent
(images turned 180 degrees, resize_with_pad 224, convert_to_uint8; state = eef position + axis-angle + gripper;
prompt; m2/noise_seed; m2/record_features False), and the reply is cut to the first replan_steps actions."""

import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KIT)
ADAPTER = os.path.join(KIT, "adapters", "pi05_openpi.py")

if not os.path.isfile(ADAPTER):
    pytest.skip("adapters/pi05_openpi.py is not in this folder (the pi0.5 example was removed)", allow_module_level=True)
if importlib.util.find_spec("openpi_client") is None:
    pytest.skip("openpi_client is not importable in this Python (the pi0.5 example adapter needs it)",
                allow_module_level=True)

REQUEST_KEYS = {"observation/image", "observation/wrist_image", "observation/state", "prompt", "m2/noise_seed",
                "m2/record_features"}
METADATA = {"m2_features": {"checkpoint_dir": "gs://openpi-assets/checkpoints/pi05_libero", "openpi_commit": "abc"}}


def _load_adapter_module():
    spec = importlib.util.spec_from_file_location("pi05_openpi_under_test", ADAPTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeClient:
    def __init__(self, host, port, actions, metadata=METADATA):
        self.host, self.port, self.actions, self.metadata = host, port, actions, metadata
        self.requests = []

    def get_server_metadata(self):
        return self.metadata

    def infer(self, element):
        self.requests.append(element)
        return {"actions": self.actions, "m2/noise_seed": int(element["m2/noise_seed"]), "server_timing": {"infer_ms": 1}}


@pytest.fixture
def adapter_with(monkeypatch):
    """adapter_with(actions, **env) -> (module, adapter, fake client)."""
    for k in ("PI05_HOST", "PI05_PORT", "PI05_REPLAN_STEPS", "PI05_RESIZE"):
        monkeypatch.delenv(k, raising=False)

    def make(actions=None, **env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        mod = _load_adapter_module()
        made = []
        chunk = np.arange(70, dtype=np.float64).reshape(10, 7) / 100 if actions is None else actions

        def factory(host, port):
            made.append(FakeClient(host, port, chunk))
            return made[-1]

        mod.make_client = factory
        return mod, mod.Adapter(), made[0]

    return make


def _obs(size=256, quat=(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)), read_only=False):
    rng = np.random.default_rng(0)
    obs = {"agentview_image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8),
           "robot0_eye_in_hand_image": rng.integers(0, 256, (size, size, 3), dtype=np.uint8),
           "robot0_eef_pos": np.array([0.1, -0.2, 1.05]), "robot0_eef_quat": np.array(quat, dtype=np.float64),
           "robot0_gripper_qpos": np.array([0.039, -0.039]), "robot0_joint_pos": np.zeros(7)}
    if read_only:
        for v in obs.values():
            v.setflags(write=False)
    return obs


def _old_image(mod, raw, size):
    """The 003 loop's lines: rotate 180 degrees, contiguous, resize_with_pad, convert_to_uint8."""
    img = np.ascontiguousarray(raw[::-1, ::-1])
    return mod.image_tools.convert_to_uint8(mod.image_tools.resize_with_pad(img, size, size))


def test_request_is_the_old_runners_request(adapter_with):
    mod, ad, client = adapter_with()
    obs = _obs()
    ad.act(obs, "pick up the alphabet soup and place it in the basket", 1234, True)
    (req,) = client.requests
    assert set(req) == REQUEST_KEYS
    for key, raw in (("observation/image", "agentview_image"), ("observation/wrist_image", "robot0_eye_in_hand_image")):
        assert req[key].dtype == np.uint8 and req[key].shape == (224, 224, 3)
        assert np.array_equal(req[key], _old_image(mod, obs[raw], 224))
    state = req["observation/state"]
    assert state.dtype == np.float64 and state.shape == (8,)
    np.testing.assert_allclose(state, [0.1, -0.2, 1.05, 0.0, 0.0, math.pi / 2, 0.039, -0.039], atol=1e-12)
    assert req["prompt"] == "pick up the alphabet soup and place it in the basket"
    assert req["m2/noise_seed"] == 1234 and type(req["m2/noise_seed"]) is int
    assert req["m2/record_features"] is False
    img, wrist, st = mod.preprocess(obs, 224)
    assert np.array_equal(img, req["observation/image"]) and np.array_equal(wrist, req["observation/wrist_image"])
    assert np.array_equal(st, state)


def test_images_are_turned_180_degrees(adapter_with):
    _, ad, client = adapter_with()
    obs = _obs(size=224)  # already 224: resize_with_pad leaves it, so only the turn shows
    obs["agentview_image"][0, 0] = (255, 0, 0)
    obs["robot0_eye_in_hand_image"][0, 223] = (0, 255, 0)
    ad.act(obs, "x", 0, True)
    (req,) = client.requests
    assert tuple(req["observation/image"][223, 223]) == (255, 0, 0)
    assert tuple(req["observation/wrist_image"][223, 0]) == (0, 255, 0)


def test_returns_the_first_replan_steps_and_the_servers_seed(adapter_with):
    _, ad, client = adapter_with()
    actions, seed = ad.act(_obs(), "x", 77, True)
    assert seed == 77 and type(seed) is int
    assert actions.dtype == np.float64 and np.array_equal(actions, client.actions[:5])


def test_dtype_of_the_reply_is_kept(adapter_with):
    _, ad, _ = adapter_with(actions=np.ones((10, 7), dtype=np.float32))
    actions, _ = ad.act(_obs(), "x", 1, False)
    assert actions.dtype == np.float32 and actions.shape == (5, 7)


def test_fewer_actions_than_replan_steps_is_an_error(adapter_with):
    _, ad, _ = adapter_with(actions=np.zeros((4, 7)))
    with pytest.raises(ValueError, match="4"):
        ad.act(_obs(), "x", 1, True)


def test_info_has_the_required_keys_and_the_server_metadata(adapter_with):
    _, ad, client = adapter_with()
    assert (client.host, client.port) == ("127.0.0.1", 8300)
    info = ad.info()
    assert info == {"model": "pi05_libero via openpi", "checkpoint": "gs://openpi-assets/checkpoints/pi05_libero",
                    "uses_seed": True, "replan_steps": 5, "resize": 224, "server_metadata": METADATA}
    json.dumps(info)


def test_settings_come_from_the_environment(adapter_with):
    _, ad, client = adapter_with(PI05_HOST="10.0.0.2", PI05_PORT="9000", PI05_REPLAN_STEPS="3", PI05_RESIZE="128")
    assert (client.host, client.port) == ("10.0.0.2", 9000)
    actions, _ = ad.act(_obs(), "x", 5, True)
    assert actions.shape == (3, 7)
    assert client.requests[0]["observation/image"].shape == (128, 128, 3)
    assert (ad.info()["replan_steps"], ad.info()["resize"]) == (3, 128)


def test_read_only_observations_are_not_changed(adapter_with):
    """The wire may hand read-only arrays; the quaternion clip of the old helper must not write into them."""
    _, ad, client = adapter_with()
    obs = _obs(quat=(0.0, 0.0, 0.0, 1.0000001), read_only=True)
    before = {k: v.copy() for k, v in obs.items()}
    ad.act(obs, "x", 3, True)
    assert all(np.array_equal(obs[k], before[k]) for k in obs)
    np.testing.assert_array_equal(client.requests[0]["observation/state"][3:6], np.zeros(3))  # zero rotation
