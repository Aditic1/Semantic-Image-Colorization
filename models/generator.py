from fastai.vision.learner import create_body
from fastai.vision.models.unet import DynamicUnet
from torchvision.models import resnet18

from config import SIZE, device


def build_res_unet(n_input=1, n_output=2, size=SIZE):
    model = resnet18(weights="IMAGENET1K_V1")
    body = create_body(model, n_in=n_input, cut=-2)
    net_G = DynamicUnet(body, n_output, (size, size)).to(device)
    return net_G
