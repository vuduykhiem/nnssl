"""BoneCTTrainer.py - SOMA bone CT MAE pretraining trainer (EffSpark3D + anatomy-biased sampling)
   Redirect patch sampling from random crops to anatomy-aware crops foreground loader on bone
"""

from nnssl.training.nnsslTrainer.masked_image_modeling.EffSparkTrainer import EffSparkMAETrainer


class EffSparkMAETrainerBoneCT(EffSparkMAETrainer):
    # Override the get_plain_dataloaders
    def get_plain_dataloaders(self, initial_patch_size):
        """Override the loader hook that BaseMAETrainer.get_dataloaders() calls.
        WHY: EffSpark inherits the MAE get_dataloaders, which builds RANDOM-crop loaders here.
        We redirect to get_foreground_dataloaders (nnsslAnatDataLoader3D) so every crop centers
        on bone. oversample=1.0 => 100% foreground-centered. Named 'plain' but returns foreground:
        we override the small hook, not the whole method, to avoid duplicating parent code."""
        return self.get_foreground_dataloaders(initial_patch_size, oversample_foreground_percent=1.0)
    
    