import torch
import pytorch_lightning as pl

import os
import logging

from pathlib import Path


HOME_PATH = str(Path())
log = logging.getLogger(__name__)


class SaveWeights(pl.Callback):
    def on_fit_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        _id = "%s" %str(pl_module.hparams.version).replace(".","_")
        path = HOME_PATH + "/weights/%s/%s/" %(pl_module.hparams.training_task,
                                               pl_module.hparams.experiment_name)
        try:
            os.makedirs(path)
        except:
            pass
        torch.save(pl_module.transformer.state_dict(), path + _id + ".pth")
        log.info("Transformer weights saved:\n\t %s" %path)
        return super().on_fit_end(trainer, pl_module)
    def on_test_start(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        _id = "%s" %str(pl_module.hparams.version).replace(".","_")
        path = HOME_PATH + "/weights/%s/%s/" %(pl_module.hparams.training_task,
                                               pl_module.hparams.experiment_name)
        try:
            os.makedirs(path)
        except:
            pass
        torch.save(pl_module.transformer.state_dict(), path + _id + ".pth")
        log.info("Transformer weights saved:\n\t %s" %path)
        return super().on_test_start(trainer, pl_module)


class EmbeddingCollector(pl.Callback):
    """Log the token embeddings on pre-training"""
    def on_validation_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        w = pl_module.transformer.embedding.token.weight.detach()
        trainer.logger.experiment.add_embedding(w, tag='token_embeddings', global_step=trainer.current_epoch)
        log.info("Token Embedding matrix is saved")
        return super().on_validation_end(trainer, pl_module)
