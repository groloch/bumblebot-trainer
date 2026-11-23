from dataclasses import dataclass


@dataclass
class EncoderConfig:
    hidden_size: int
    num_layers: int
    intermediate_size: int
    num_heads: int

@dataclass
class CFEncoderConfig(EncoderConfig):
    compressed_dim: int
    smolgen_dim: int
    gen_dim: int


@dataclass
class CFCEncoderConfig(CFEncoderConfig):
    layer_dropout_max: float

    def __post_init__(self):
        if not 0.0 <= self.layer_dropout_max < 1.0:
            raise ValueError('model.encoder.layer_dropout_max must be in [0, 1)')

@dataclass
class LoopedEncoderConfig(CFCEncoderConfig):
    num_looped_layers: int

@dataclass
class PredictorConfig(EncoderConfig):
    pass

@dataclass
class EmbeddingCompressorConfig:
    hidden_size: int


@dataclass
class DraftModelConfig:
    hidden_size: int


@dataclass
class ModelConfig:
    input_size: int
    hidden_size: int
    intermediate_size: int
    encoder_name: str
    encoder_config: EncoderConfig = None


@dataclass
class SSLModelConfig:
    input_size: int
    hidden_size: int
    intermediate_size: int
    encoder_name: str
    encoder_config: EncoderConfig = None
