import torch

from oddeye_matcher.data_io_roma_traced import TracedRoMaWrapper


def load_roma_traced(traced_path, coarse_res):
    """
    Load a traced RoMa model for faster inference.

    Args:
        traced_path: path to the traced .pt file
        coarse_res: Resolution the model was traced with (must match)

    Returns:
        The wrapper's from_cv_imgs(img0_bgr, img1_bgr, points=None) callable.
    """
    device = torch.device('cuda:{}'.format(0) if torch.cuda.is_available() else 'cpu')

    print(f'Loading traced RoMa from: {traced_path}')
    print(f'  Expected input resolution: {coarse_res}x{coarse_res}')

    wrapper = TracedRoMaWrapper(traced_path, device=device, resolution=coarse_res)
    return wrapper.from_cv_imgs
