import numpy as np
import pytest
import torch

from mcgnn.camera import bin_centres, decode_degrees, degrees_to_bins, encode_degrees


def test_mu_law_round_trip_and_clipping():
    degrees = torch.tensor([[-30.0, -10.0], [-0.3, 0.0], [2.5, 10.0], [7.0, 45.0]])
    encoded = encode_degrees(degrees)
    assert encoded.abs().max() <= 1.0
    back = decode_degrees(encoded)
    torch.testing.assert_close(back, degrees.clamp(-10, 10), atol=1e-4, rtol=1e-4)


@pytest.mark.slow
def test_tables_and_bins_match_the_simulator_codec():
    pytest.importorskip("minestudio", exc_type=ImportError)
    from mcgnn.actions import VPTActionCodec, gamewam_to_env
    from mcgnn.camera import CameraTables

    tables, codec = CameraTables.build(), VPTActionCodec()
    assert tables.null_joint == codec.null_camera_index
    rng = np.random.default_rng(0)
    degrees = rng.normal(0, 4, (2000, 2))
    degrees[::7] *= 5  # some beyond the ±10° clip
    vectors = np.zeros((2000, 22), dtype=np.float32)
    vectors[:, :2] = degrees
    _, joint = codec.env_to_policy(gamewam_to_env(vectors))
    bins = degrees_to_bins(torch.tensor(degrees)).numpy()
    np.testing.assert_array_equal(tables.bins_to_joint[bins[:, 0], bins[:, 1]], joint)
    np.testing.assert_array_equal(tables.joint_to_bins[joint], bins)
    quantizer = codec._transformer.quantizer  # pyright: ignore[reportPrivateUsage]
    np.testing.assert_allclose(quantizer.undiscretize(np.arange(11)), bin_centres(), atol=1e-5)
    # A button class that turns the camera off ignores any camera class.
    off = int(np.flatnonzero(tables.camera_off)[0])
    assert np.allclose(codec.policy_to_env(off, 0)["camera"], 0.0)
