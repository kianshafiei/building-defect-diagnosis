import segmentation_models_pytorch as smp

from defects import CLASSES


def build_model(pretrained=True):
    return smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet" if pretrained else None,
        decoder_channels=(128, 64, 32, 16, 8),
        classes=len(CLASSES),
        activation=None,
    )
