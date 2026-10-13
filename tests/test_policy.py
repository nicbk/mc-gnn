import numpy as np
import torch

from mcgnn.actions import N_BUTTON_CLASSES, N_CAMERA_CLASSES
from mcgnn.features.encoders import HEIGHT, TOKENS_PER_STEP, WIDTH, resize_frames
from mcgnn.features.quantize import dequantize, quantize, roundtrip
from mcgnn.policy import Policy, PolicyConfig, bc_loss

T = 6  # spatial tokens per step in the tiny test policy
_TINY = PolicyConfig(
    n_tasks=5,
    tokens_per_step=T,
    feature_dim=32,
    d_model=32,
    router_layers=1,
    temporal_layers=1,
    heads=4,
    max_steps=8,
    dropout=0.0,
)


def test_resize_keeps_whole_frame_and_aspect():
    frames = np.zeros((2, 360, 640, 3), dtype=np.uint8)
    frames[:, :, -10:] = 255  # a bright strip at the right edge must survive
    frames[:, -10:, :] = 128  # and the hotbar row at the bottom
    out = resize_frames(frames, torch.device("cpu"))
    assert out.shape == (2, 3, HEIGHT, WIDTH)
    assert WIDTH / HEIGHT == 640 / 360  # 16:9 kept: nothing is squashed or cropped
    assert out[:, :, :, -1].mean() > 0.9
    assert 0.4 < out[:, :, -1, : WIDTH // 2].mean() < 0.6
    assert TOKENS_PER_STEP == (HEIGHT // 16) * (WIDTH // 16) == 576


def test_int8_round_trip_is_close_and_keeps_shape():
    tokens = torch.randn(3, 5, 64) * torch.linspace(0.1, 10, 5)[None, :, None]
    q, scale = quantize(tokens)
    assert q.dtype == torch.int8
    assert scale.shape == (3, 5)
    back = dequantize(q, scale)
    # absmax per token: error at most half a step of that token's scale (+ fp16 scale rounding)
    step = tokens.abs().amax(-1, keepdim=True) / 127
    assert ((back - tokens).abs() <= 0.51 * step + 1e-2 * step).all()
    torch.testing.assert_close(roundtrip(tokens), back)


def test_policy_output_shapes():
    policy = Policy(_TINY)
    b, s = 2, 6
    bl, cl = policy(torch.randn(b, s, T, 32), torch.tensor([1, 0]))
    assert bl.shape == (b, s, 4, N_BUTTON_CLASSES)
    assert cl.shape == (b, s, 4, N_CAMERA_CLASSES)


def test_policy_is_causal():
    torch.manual_seed(0)
    policy = Policy(_TINY).eval()
    feats = torch.randn(1, 6, T, 32)
    altered = feats.clone()
    altered[:, 4:] += 5.0  # change only the future
    with torch.no_grad():
        a, _ = policy(feats, torch.tensor([1]))
        b, _ = policy(altered, torch.tensor([1]))
    torch.testing.assert_close(a[:, :4], b[:, :4])


def test_policy_overfits_one_batch():
    torch.manual_seed(0)
    policy = Policy(_TINY)
    feats = torch.randn(4, 6, T, 32)
    tasks = torch.tensor([1, 2, 3, 4])
    buttons = torch.randint(0, N_BUTTON_CLASSES, (4, 6, 4))
    camera = torch.randint(0, N_CAMERA_CLASSES, (4, 6, 4))
    valid = torch.ones_like(buttons, dtype=torch.bool)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        m = bc_loss(*policy(feats, tasks), buttons, camera, valid, null_camera_index=60)
        opt.zero_grad()
        m["loss"].backward()
        opt.step()
        first = first if first is not None else float(m["loss"].detach())
    assert float(m["loss"].detach()) < 0.2 * first


def test_camera_loss_ignores_null_camera():
    logits_b = torch.zeros(1, 1, 2, N_BUTTON_CLASSES)
    logits_c = torch.zeros(1, 1, 2, N_CAMERA_CLASSES)
    buttons = torch.zeros(1, 1, 2, dtype=torch.long)
    camera = torch.full((1, 1, 2), 60)
    m = bc_loss(logits_b, logits_c, buttons, camera, torch.ones(1, 1, 2, dtype=torch.bool), 60)
    assert float(m["camera_nll"]) == 0.0


def test_factorised_and_flow_heads_shapes():
    from dataclasses import replace

    feats, tasks = torch.randn(2, 6, T, 32), torch.tensor([1, 0])
    _, factorised = Policy(replace(_TINY, camera_head="factorised"))(feats, tasks)
    assert factorised.shape == (2, 6, 4, 22)
    flow_policy = Policy(replace(_TINY, camera_head="flow"))
    _, cond = flow_policy(feats, tasks)
    assert cond.shape == (2, 6, 32)
    sample = flow_policy.camera_head.sample(cond.flatten(0, 1), temperature=1.0)  # pyright: ignore[reportCallIssue]
    assert sample.shape == (12, 4, 2)
    assert sample.abs().max() <= 1.0


def test_flow_head_learns_a_known_target():
    """Known answer: two conditions with fixed targets; deterministic samples must match."""
    from mcgnn.policy import FlowCameraHead

    torch.manual_seed(0)
    head = FlowCameraHead(d_model=8, ticks=4, hidden=128)
    cond = torch.eye(8)[:2]  # two distinct step vectors
    target = torch.tensor([[[0.5, -0.2]] * 4, [[-0.7, 0.1], [0.0, 0.3], [0.2, 0.2], [0.9, -0.9]]])
    mask = torch.ones(2, 4, dtype=torch.bool)
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for _ in range(1500):
        loss = head.loss(cond.repeat(32, 1), target.repeat(32, 1, 1), mask.repeat(32, 1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = head.sample(cond, temperature=0.0, steps=20)
    torch.testing.assert_close(out, target, atol=0.08, rtol=0)
    # Masked ticks add no error term: with every tick masked the loss is exactly 0.
    # (Their values still enter the network's input, as the chunk is modelled jointly.)
    none = torch.zeros_like(mask)
    assert float(head.loss(cond, target, none)) == 0.0
