# Architecture

BaFuse maps two 128-point voltage curves and a five-element physics vector to one normalized SoH scalar. Discharge and charge use independently parameterized CNN1D encoders. A two-layer MLP encodes physics. Each embedding has width 32. Concatenation feeds a 96 ? 64 ? 32 ? 1 regression head.

The two-modality comparisons independently encode discharge and charge into 32-dimensional embeddings and concatenate them. ResNet-2M, DenseNet-2M, ConvNeXt-2M and TCN-2M have separate architecture files. TCN-2M belongs to the frozen benchmark comparison, while the packaged inference registry covers BaFuse and the three 2M comparison checkpoints distributed here.

The SoH pipeline and charge-based PyDMA are independent. The Streamlit RAG panel presents scientific context through the retrieval and generation service when its index and configured endpoints are available.
