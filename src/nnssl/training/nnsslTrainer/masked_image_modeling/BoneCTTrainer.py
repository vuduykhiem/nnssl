"""BoneCTTrainer.py - SOMA bone CT MAE pretraining trainer (EffSpark3D + anatomy-biased sampling)
   Redirect patch sampling from random crops to anatomy-aware crops foreground loader on bone
"""
import torch
from nnssl.architectures.get_network_by_name import get_network_by_name
from nnssl.architectures.spark_model import EfficientSpark3D
from nnssl.architectures.spark_utils import convert_to_spark_cnn
from nnssl.adaptation_planning.adaptation_plan import AdaptationPlan, ArchitecturePlans
from nnssl.training.nnsslTrainer.masked_image_modeling.EffSparkTrainer import EffSparkMAETrainer

from torch import autocast
from nnssl.utilities.helpers import dummy_context
from nnssl.architectures import spark_utils

BONE_WINDOW        = (-350.0, 1150.0)   # W=1500 L=400  
SOFT_TISSUE_WINDOW = (-160.0,  240.0)   # W=400  L=40
TARGET_CLIP        = (-1000.0, 2000.0)  # 


class EffSparkMAETrainerBoneCT(EffSparkMAETrainer):
    def __init__(self, plan, configuration_name, fold, pretrain_json, device=torch.device("cuda")):
        """Set the asymmetric channel counts BEFORE initialize() builds the net."""
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_input_channels  = 2      # bone + soft-tissue windows
        self.num_output_channels = 1      # single HU reconstruction
        self.num_epochs = 250

    # Override the get_plain_dataloaders
    def get_plain_dataloaders(self, initial_patch_size):
        """Override the loader hook that BaseMAETrainer.get_dataloaders() calls.
        WHY: EffSpark inherits the MAE get_dataloaders, which builds RANDOM-crop loaders here.
        We redirect to get_foreground_dataloaders (nnsslAnatDataLoader3D) so every crop centers
        on bone. oversample=1.0 => 100% foreground-centered. Named 'plain' but returns foreground:
        we override the small hook, not the whole method, to avoid duplicating parent code."""
        return self.get_foreground_dataloaders(initial_patch_size, oversample_foreground_percent=1.0)
    
    def build_architecture_and_adaptation_plan(self, config_plan, num_input_channels, num_output_channels):

        """Why do we need to build the architecture here?
        Same as EffSpark's build, but (a) 2-in/1-out from the args above, and (b) record
        pretrain_num_input_channels = 2 (EffSpark hardcodes 1 — the downstream-load trap)."""
        network = get_network_by_name(config_plan, "ResEncL", num_input_channels, num_output_channels, deep_supervision=False)
        network.encoder = convert_to_spark_cnn(network.encoder) # Why do we need this?
        actual_network = EfficientSpark3D(network)
        adapt_plan = AdaptationPlan(architecture_plans=ArchitecturePlans("ResEncL"),
                                    pretrain_plan=self.plan,
                                    pretrain_num_input_channels=num_input_channels,
                                    recommended_downstream_patchsize=self.recommended_downstream_patchsize,
                                    key_to_encoder="encoder.stages",
                                    key_to_stem="encoder.stem",
                                    keys_to_in_proj=("encoder.stem.convs.0.conv", "encoder.stem.convs.0.all_modules.0"))
        return actual_network, adapt_plan

    def _to_window(self, x: torch.Tensor) -> torch.Tensor:
        """Window the input to bone + soft-tissue then concat together as 2-channel input
        x: (B, 1, X, Y, Z) raw HU. Return (B, 2, X, Y, Z), each clipped then min-max normalized to [0, 1]"""
        lo, hi = BONE_WINDOW
        bone = (x.clamp(lo, hi) - lo) / (hi - lo)
        lo, hi = SOFT_TISSUE_WINDOW    
        soft = (x.clamp(lo, hi) - lo) / (hi - lo)
        return torch.cat([bone, soft], dim=1) # B , 2, X, Y, Z
    
    def _to_norm_hu(self, x: torch.Tensor) -> torch.Tensor:
         """[B,1,X,Y,Z] raw HU -> [B,1,X,Y,Z] clip + per-sample z-score (nnssl ZScore convention).
         WHY per-sample: matches nnssl's ZScoreNormalization; zero-mean/unit-var = well-conditioned MSE."""
         lo, hi = TARGET_CLIP
         x = x.clamp(lo, hi)
         dims = (1, 2, 3, 4)
         mean = x.mean(dim=dims, keepdim=True)
         std = x.std(dim=dims, keepdim=True).clamp_min(1e-6)
         return (x - mean) / std
    
    def train_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)  # (B, 1, X, Y, Z) raw HU
        enc_input = self._to_window(data) # (B, 2, X, Y, Z) bone + soft-tissue windows
        target = self._to_norm_hu(data)  # (B, 1, X, Y, Z) clip + per-sample z-score
        mask = self.mask_creation(self.batch_size, self.config_plan.patch_size,
                                  self.mask_percentage).to(self.device, non_blocking=True)
        spark_utils._cur_active = mask
        self.optimizer.zero_grad(set_to_none=True)

        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(enc_input)
            # del data
            l = self.loss(prediction=output, groundtruth=target, mask=mask)
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {"loss": l.detach().cpu().numpy()}
    
    def validation_step(self, batch:dict) -> dict:
        with torch.no_grad():
            data = batch["data"].to(self.device, non_blocking=True)  # (B, 1, X, Y, Z) raw HU
            enc_input = self._to_window(data) # (B, 2, X, Y, Z) bone + soft-tissue windows
            target = self._to_norm_hu(data)  # (B, 1, X, Y, Z) clip + per-sample z-score
            mask = self.mask_creation(self.batch_size, self.config_plan.patch_size,
                                  self.mask_percentage).to(self.device, non_blocking=True)
            spark_utils._cur_active = mask

            with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
                output = self.network(enc_input)
                l = self.loss(prediction=output, groundtruth=target, mask=mask)
            return {"loss": l.detach().cpu().numpy()}

