from dataclasses import dataclass

from omegaconf import DictConfig

from .transformer import VitEncoderConfig, VitDecoderConfig

__all__ = ["JepaConfig"]


@dataclass
class JepaConfig:
    encoder_cfg: VitEncoderConfig
    decoder_cfg: VitDecoderConfig

    model_type = "JepaTrainer"

    def __post_init__(self):

        if isinstance(self.encoder_cfg, (dict, DictConfig)):
            self.encoder_cfg = VitEncoderConfig(**self.encoder_cfg)

        assert isinstance(
            self.encoder_cfg, VitEncoderConfig
        ), f"Expected encoder_cfg of type VitEncoderConfig, got {type(self.encoder_cfg)}"

        if isinstance(self.decoder_cfg, (dict, DictConfig)):
            self.decoder_cfg = VitDecoderConfig(**self.decoder_cfg)

        assert isinstance(
            self.decoder_cfg, VitDecoderConfig
        ), f"Expected decoder_cfg of type VitDecoderConfig, got {type(self.decoder_cfg)}"

        self.decoder_cfg.encoder_sequence_length = self.encoder_cfg.full_sequence_length
        self.decoder_cfg.encoder_embedding_dim = self.encoder_cfg.embedding_dim

        self.init_dict = dict(
            encoder_cfg=self.encoder_cfg.init_dict,
            decoder_cfg=self.decoder_cfg.init_dict,
        )

    def __repr__(self) -> str:
        return f"Encoder Config: {self.encoder_cfg}\nDecoder Config: {self.decoder_cfg}"
