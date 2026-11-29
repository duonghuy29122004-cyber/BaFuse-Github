from .bafuse import BaFuseSoH, CNNVoltageEncoder
from .convnext import ConvNeXt2MSoH
from .densenet import DenseNet2MSoH
from .resnet import ResNet1DVoltageEncoder, TwoModalitySoH

DEFAULT_MODEL = "BaFuse"
MODEL_NAMES = (DEFAULT_MODEL, "ResNet-2M", "DenseNet-2M", "ConvNeXt-2M")


def build_model(name):
    """
    Tạo mô hình runtime đã đóng gói.

    Registry này phủ BaFuse/CNN-3M và ba 2M checkpoint: ResNet, DenseNet,
    ConvNeXt. TCN-2M thuộc frozen benchmark và có class riêng trong training,
    nhưng không phải checkpoint inference được registry đóng gói.
    """
    builders = {
        DEFAULT_MODEL: lambda: BaFuseSoH(CNNVoltageEncoder),
        "ResNet-2M": lambda: TwoModalitySoH(ResNet1DVoltageEncoder),
        "DenseNet-2M": DenseNet2MSoH,
        "ConvNeXt-2M": ConvNeXt2MSoH,
    }
    return builders[name]()
