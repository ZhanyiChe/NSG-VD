from utils.experiment_utils import set_seed
from data.utils import get_generation_models
from omegaconf import DictConfig
from models.deep_mmd import deep_MMD
from models.discriminators import SWINDiscriminator
from models.tall import SingleSwinBlockDiscriminator
from utils.train_utils import *
from utils.data_utils import *
from omegaconf import OmegaConf
import torch.optim as optim
from loguru import logger
from tqdm import tqdm
import torch.nn as nn
import hydra
from tabulate import tabulate
import torch
from torchinfo import summary
import os
import random
import numpy as np
from hydra.utils import to_absolute_path
from torch.utils.tensorboard import SummaryWriter

CHECKPOINT_FORMAT_VERSION = 1
RESUME_CHECKPOINT_NAME = "last_training_state.pth"
PRIMARY_VAL_SETTING = "refMSRVTT-testMSRVTT"
VAL_SETTINGS = {
    PRIMARY_VAL_SETTING: {
        "ref_model": "MSR-VTT",
        "real_model": "MSR-VTT",
    },
    "refMSRVTT-testK400": {
        "ref_model": "MSR-VTT",
        "real_model": "Kinetics-400",
    },
    "refK400-testMSRVTT": {
        "ref_model": "Kinetics-400",
        "real_model": "MSR-VTT",
    },
    "refK400-testK400": {
        "ref_model": "Kinetics-400",
        "real_model": "Kinetics-400",
    },
}


def _capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(rng_state):
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])
    if torch.cuda.is_available() and rng_state["cuda"] is not None:
        torch.cuda.set_rng_state_all(rng_state["cuda"])


def _write_validation_results(writer, setting_name, results, global_step):
    """Write one validation setting without colliding with other settings."""
    for fake, _, auroc in results:
        metric_name = "Mean" if fake == "Mean" else fake
        writer.add_scalar(
            f"val/{setting_name}/{metric_name}_AUROC",
            auroc,
            global_step=global_step,
        )


def _run_all_validation_settings(run_validation_setting):
    """Run all settings while preserving the original validation RNG effect."""
    rng_state_before_original_validation = _capture_rng_state()
    results = {
        PRIMARY_VAL_SETTING: run_validation_setting(PRIMARY_VAL_SETTING)
    }
    rng_state_after_original_validation = _capture_rng_state()

    # Use the same MSR-VTT validation shuffle with the alternative reference.
    _restore_rng_state(rng_state_before_original_validation)
    results["refK400-testMSRVTT"] = run_validation_setting(
        "refK400-testMSRVTT"
    )
    _restore_rng_state(rng_state_after_original_validation)

    # Use the same K400 validation shuffle for both reference distributions.
    rng_state_before_k400_validation = _capture_rng_state()
    results["refMSRVTT-testK400"] = run_validation_setting(
        "refMSRVTT-testK400"
    )
    _restore_rng_state(rng_state_before_k400_validation)
    results["refK400-testK400"] = run_validation_setting(
        "refK400-testK400"
    )

    # Additional settings must not affect the next epoch's training RNG state.
    _restore_rng_state(rng_state_after_original_validation)
    return results


def _training_signature(cfg):
    """Configuration fields that must stay unchanged for an exact resume."""
    trainer = OmegaConf.to_container(cfg.trainer, resolve=True)
    for mutable_key in ("max_epochs", "checkpoint_interval", "resume_from"):
        trainer.pop(mutable_key, None)
    return {
        "seed": cfg.seed,
        "task_type": cfg.task_type,
        "model": OmegaConf.to_container(cfg.model, resolve=True),
        "data": OmegaConf.to_container(cfg.data, resolve=True),
        "trainer": trainer,
    }


def _load_training_checkpoint(path, cfg):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    required_keys = {
        "format_version",
        "model_state_dict",
        "optimizer_state_dict",
        "completed_epoch",
        "global_step",
        "best_val_auroc",
        "last_val_results",
        "last_val_global_step",
        "rng_state",
        "training_signature",
    }
    missing_keys = required_keys.difference(checkpoint)
    if missing_keys:
        raise ValueError(
            f"Resume checkpoint {path} is missing keys: {sorted(missing_keys)}. "
            "A model-only best_ckpt.pth cannot be used for exact resume."
        )
    if checkpoint["format_version"] != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported resume checkpoint format {checkpoint['format_version']} "
            f"(expected {CHECKPOINT_FORMAT_VERSION})."
        )
    if checkpoint["training_signature"] != _training_signature(cfg):
        raise ValueError(
            "The current model/data/optimizer configuration does not match the resume checkpoint."
        )
    return checkpoint


def _save_training_checkpoint(path, model, optimizer, completed_epoch, global_step,
                              best_val_auroc, last_val_results, last_val_global_step, cfg,
                              best_val_aurocs=None, last_val_results_by_setting=None):
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "completed_epoch": completed_epoch,
        "global_step": global_step,
        "best_val_auroc": best_val_auroc,
        "last_val_results": last_val_results,
        "last_val_global_step": last_val_global_step,
        "rng_state": _capture_rng_state(),
        "training_signature": _training_signature(cfg),
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    if best_val_aurocs is not None:
        checkpoint["best_val_aurocs"] = dict(best_val_aurocs)
    if last_val_results_by_setting is not None:
        checkpoint["last_val_results_by_setting"] = dict(last_val_results_by_setting)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = f"{path}.tmp"
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


@hydra.main(config_path="configs/nsg-vd-224x224", config_name="standard.yaml", version_base=None)
def main(cfg: DictConfig):
    log_dir = os.path.join(cfg.log_path, cfg.experiment_name)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"output.txt")
    logger.add(log_file, format="{time} {level} {message}", level="INFO", rotation="10 MB", compression="zip")
    logger.info(OmegaConf.to_yaml(cfg))

    resume_checkpoint = None
    resume_from = cfg.trainer.get("resume_from", None)
    if resume_from:
        resume_path = to_absolute_path(os.path.expanduser(str(resume_from)))
        if not os.path.isfile(resume_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = _load_training_checkpoint(resume_path, cfg)
        start_epoch = int(resume_checkpoint["completed_epoch"])
        global_step = int(resume_checkpoint["global_step"])
        best_val_auroc = float(resume_checkpoint["best_val_auroc"])
        last_val_results = resume_checkpoint["last_val_results"]
        last_val_global_step = resume_checkpoint["last_val_global_step"]
        best_val_aurocs = {
            setting_name: -float("inf") for setting_name in VAL_SETTINGS
        }
        best_val_aurocs.update(resume_checkpoint.get("best_val_aurocs", {}))
        if "best_val_aurocs" not in resume_checkpoint:
            best_val_aurocs[PRIMARY_VAL_SETTING] = best_val_auroc
        best_val_auroc = float(best_val_aurocs[PRIMARY_VAL_SETTING])
        last_val_results_by_setting = {
            setting_name: None for setting_name in VAL_SETTINGS
        }
        last_val_results_by_setting.update(
            resume_checkpoint.get("last_val_results_by_setting", {})
        )
        if "last_val_results_by_setting" not in resume_checkpoint:
            last_val_results_by_setting[PRIMARY_VAL_SETTING] = last_val_results
        if start_epoch >= cfg.trainer.max_epochs:
            raise ValueError(
                f"Resume checkpoint already completed {start_epoch} epochs, but "
                f"trainer.max_epochs is {cfg.trainer.max_epochs}."
            )
        writer = SummaryWriter(log_dir=log_dir, purge_step=global_step)
        if last_val_global_step == global_step:
            for setting_name, setting_results in last_val_results_by_setting.items():
                if setting_results is not None:
                    _write_validation_results(
                        writer, setting_name, setting_results, global_step
                    )
            writer.flush()
        logger.info(
            f"Resuming from {resume_path}: completed_epoch={start_epoch}, "
            f"global_step={global_step}, best_val_aurocs={best_val_aurocs}, "
            f"tensorboard_purge_step={global_step}"
        )
    else:
        start_epoch = 0
        global_step = 0
        best_val_auroc = - float("inf")
        last_val_results = None
        last_val_global_step = None
        best_val_aurocs = {
            setting_name: -float("inf") for setting_name in VAL_SETTINGS
        }
        last_val_results_by_setting = {
            setting_name: None for setting_name in VAL_SETTINGS
        }
        writer = SummaryWriter(log_dir=log_dir)

    set_seed(cfg.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------------------- Model ---------------------------------- #
    if cfg.model.name in ["Velocity_Single_TALL_MMD", "Score_Single_TALL_MMD"]:
        logger.info("Using single layer of TALL_MMD model")
        discriminator = SingleSwinBlockDiscriminator(num_features=cfg.model.feature_dim)
    else:
        raise ValueError(f"Unsupported model: {cfg.model.name}")
    model = deep_MMD(discriminator=discriminator, 
                        sigma=cfg.model.sigma, 
                        sigma0=cfg.model.sigma0, 
                        epsilon=cfg.model.epsilon, 
                        img_size=cfg.model.img_size, 
                        is_yy_zero=cfg.model.is_yy_zero,
                        is_smooth=cfg.model.is_smooth)
    model = model.to(device)
    
    summary(model)

    if torch.cuda.device_count() >= cfg.trainer.num_gpus and cfg.trainer.num_gpus > 1:
        logger.info(f"Using {cfg.trainer.num_gpus} GPUs for data parallelism.")
        model.net = nn.DataParallel(model.net, device_ids=cfg.trainer.device_ids[:cfg.trainer.num_gpus])
    
    # ----------------------------------- Data ----------------------------------- #
    if cfg.task_type == "standard":
        pn_ratio = 1
    elif cfg.task_type == "unbalance":
        pn_ratio = cfg.data.pn_ratio
    else:
        raise ValueError(f"Unsupported task type: {cfg.task_type}")

    filter_frames = cfg.data.filter_frames if "filter_frames" in cfg.data else False
    train_datasets = get_score_datasets(cfg.data, 
                                        "train",
                                        load_len=cfg.data.train_load_len,
                                        generation_model=cfg.data.generation_model,
                                        real_model=cfg.data.train_real_model,
                                        filter=cfg.data.filter_nsg,
                                        pn_ratio=pn_ratio,
                                        filter_frames=filter_frames,
                                        resolution_size=cfg.data.resolution_size)
    train_loaders = get_data_loaders_for_mmd(cfg.data, 
                                            train_datasets,
                                            batch_size=cfg.data.batch_size)
          
    if cfg.data.get("ref_models", None) is not None:
        ref_loaders = get_ref_dataloaders(cfg.data, 
                                          cfg.data.ref_models,
                                        mode=cfg.data.ref_mode,
                                        filter_frames=filter_frames)
    else:
        ref_loader = get_ref_dataloader(cfg.data, 
                                        cfg.data.ref_model,
                                        mode=cfg.data.ref_mode,
                                        filter_frames=filter_frames,
                                        resolution_size=cfg.data.resolution_size)                              
    val_dataloaders = {}
    generation_models = get_generation_models(cfg.data.dataset_name)
    for fake_model in generation_models["fake"]["val"]:
        for real_model in get_generation_models(cfg.data.dataset_name)["real"]["test"]:
            val_datasets = get_score_datasets(cfg.data, 
                                              "val",
                                              real_model=real_model,
                                              generation_model=fake_model,
                                              load_len=cfg.data.val_load_len,
                                              filter=False,
                                              pn_ratio=1,
                                              filter_frames=filter_frames,
                                              resolution_size=cfg.data.resolution_size,)
            val_loaders = get_data_loaders_for_mmd(cfg.data, val_datasets, batch_size=cfg.data.val_batch_size)
            val_dataloaders[f"{fake_model}/{real_model}"] = val_loaders

    # Keep the original MSR-VTT validation construction above unchanged. Build
    # only the additional Kinetics-400 data here, then restore RNG state so data
    # setup for the new validation settings cannot change the training sequence.
    rng_state_after_original_data_setup = _capture_rng_state()
    k400_ref_loader = get_ref_dataloader(
        cfg.data,
        "Kinetics-400",
        mode="test",
        filter_frames=filter_frames,
        resolution_size=cfg.data.resolution_size,
    )
    k400_val_dataloaders = {}
    for fake_model in generation_models["fake"]["val"]:
        val_datasets = get_score_datasets(
            cfg.data,
            "val",
            real_model="Kinetics-400",
            generation_model=fake_model,
            load_len=cfg.data.val_load_len,
            filter=False,
            pn_ratio=1,
            filter_frames=filter_frames,
            resolution_size=cfg.data.resolution_size,
        )
        val_loaders = get_data_loaders_for_mmd(
            cfg.data, val_datasets, batch_size=cfg.data.val_batch_size
        )
        k400_val_dataloaders[f"{fake_model}/Kinetics-400"] = val_loaders
    _restore_rng_state(rng_state_after_original_data_setup)

    val_dataloaders_by_real_model = {
        "MSR-VTT": val_dataloaders,
        "Kinetics-400": k400_val_dataloaders,
    }

    def run_validation_setting(setting_name):
        setting = VAL_SETTINGS[setting_name]
        validation_loaders = val_dataloaders_by_real_model[setting["real_model"]]
        if setting["ref_model"] == "MSR-VTT":
            if cfg.data.get("ref_models", None) is not None and ref_loaders is not None:
                return val_dMMD(
                    model,
                    validation_loaders,
                    ref_dataloaders=ref_loaders,
                    ref_len=cfg.data.ref_load_len,
                    global_step=global_step,
                    writer=None,
                    ref_ratio=cfg.data.ref_ratio,
                )
            reference_loader = ref_loader
        else:
            reference_loader = k400_ref_loader
        return val_dMMD(
            model,
            validation_loaders,
            ref_dataloader=reference_loader,
            ref_len=cfg.data.ref_load_len,
            global_step=global_step,
            writer=None,
        )

    # ----------------------------------- Train ---------------------------------- #
    if cfg.trainer.optimizer.name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=cfg.trainer.optimizer.lr, weight_decay=cfg.trainer.optimizer.weight_decay)
    elif cfg.trainer.optimizer.name == "adamW":
        optimizer = optim.AdamW(model.parameters(), lr=cfg.trainer.optimizer.lr, weight_decay=cfg.trainer.optimizer.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {cfg.trainer.optimizer.name}")

    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        _restore_rng_state(resume_checkpoint["rng_state"])
        logger.success(
            f"Restored model, optimizer, and RNG state; continuing at epoch {start_epoch + 1}."
        )

    checkpoint_interval = int(cfg.trainer.get("checkpoint_interval", 1))
    if checkpoint_interval <= 0:
        raise ValueError("trainer.checkpoint_interval must be a positive integer")
    resume_checkpoint_path = os.path.join(cfg.save_ckpt_path, RESUME_CHECKPOINT_NAME)
    
    # train logics
    try:
        with tqdm(
            range(start_epoch, cfg.trainer.max_epochs),
            desc="Epochs",
            unit="epoch",
            position=0,
            initial=start_epoch,
            total=cfg.trainer.max_epochs,
        ) as epoch_pbar:
            for epoch in epoch_pbar:
                if cfg.task_type == "standard":
                    train_results = train_dMMD(model, train_loaders, optimizer, device, global_step, writer)
                elif cfg.task_type == "unbalance":
                    train_results = train_dMMD_unbalance(model, train_loaders, optimizer, device, global_step, writer)
                else:
                    raise ValueError(f"Unsupported task type: {cfg.task_type}")
                global_step = train_results['global_step']
                epoch_pbar.set_postfix({
                    **train_results,
                })
                train_info = " | ".join([f"{key}: {value:.4e}" if isinstance(value, float) else f"{key}: {value}"
                             for key, value in train_results.items()])
                if (epoch+1) % cfg.trainer.val_check_interval == 0:
                    val_results_by_setting = _run_all_validation_settings(
                        run_validation_setting
                    )

                    last_val_results_by_setting = val_results_by_setting
                    last_val_results = val_results_by_setting[PRIMARY_VAL_SETTING]
                    last_val_global_step = global_step
                    for setting_name in VAL_SETTINGS:
                        val_results = val_results_by_setting[setting_name]
                        _write_validation_results(
                            writer, setting_name, val_results, global_step
                        )
                        val_info = tabulate(
                            val_results,
                            headers=["Fake", "Real", "Auroc"],
                            tablefmt="grid",
                        )
                        logger.info(
                            f"Epoch {epoch+1:2}/{cfg.trainer.max_epochs:2}\n"
                            f"Validation Setting: {setting_name}\n"
                            f"Train Info: {train_info} \n{val_info}"
                        )

                        val_auroc = val_results[-1][-1]
                        if val_auroc > best_val_aurocs[setting_name]:
                            logger.info(
                                f"[{setting_name}] Current auroc({val_auroc:.4f}) > "
                                f"Best auroc({best_val_aurocs[setting_name]:.4f})"
                            )
                            best_val_aurocs[setting_name] = val_auroc
                            best_model_save_path = os.path.join(
                                cfg.save_ckpt_path,
                                f"best_ckpt_{setting_name}.pth",
                            )
                            os.makedirs(
                                os.path.dirname(best_model_save_path), exist_ok=True
                            )
                            torch.save(model.state_dict(), best_model_save_path)
                            logger.success(f"Model saved at {best_model_save_path}")

                            # Preserve the original checkpoint name for existing
                            # evaluation scripts and downstream commands.
                            if setting_name == PRIMARY_VAL_SETTING:
                                legacy_best_model_save_path = os.path.join(
                                    cfg.save_ckpt_path, "best_ckpt.pth"
                                )
                                torch.save(
                                    model.state_dict(), legacy_best_model_save_path
                                )
                                logger.success(
                                    f"Model saved at {legacy_best_model_save_path}"
                                )
                    best_val_auroc = best_val_aurocs[PRIMARY_VAL_SETTING]
                if cfg.data.feature_type == "score":
                    ckpt_path = os.path.join(cfg.save_ckpt_path, f"ckpt_{epoch+1}.pth")
                    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
                    torch.save(model.state_dict(), ckpt_path)
                    logger.success(f"Model saved at {ckpt_path}")
                else:
                    logger.info(
                        f"Epoch {epoch+1:2}/{cfg.trainer.max_epochs:2}\nTrain Info: {train_info}"
                    )

                completed_epoch = epoch + 1
                if completed_epoch % checkpoint_interval == 0 or completed_epoch == cfg.trainer.max_epochs:
                    writer.flush()
                    _save_training_checkpoint(
                        resume_checkpoint_path,
                        model,
                        optimizer,
                        completed_epoch,
                        global_step,
                        best_val_auroc,
                        last_val_results,
                        last_val_global_step,
                        cfg,
                        best_val_aurocs=best_val_aurocs,
                        last_val_results_by_setting=last_val_results_by_setting,
                    )
                    logger.success(
                        f"Resume checkpoint saved at {resume_checkpoint_path} "
                        f"(completed_epoch={completed_epoch}, global_step={global_step})"
                    )

        # save model ckpts
        model_save_path = os.path.join(cfg.save_ckpt_path, f"final_ckpt.pth")
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        torch.save(model.state_dict(), model_save_path)
        logger.success(f"Model saved at {model_save_path}")
    finally:
        writer.close()
    
if __name__ == "__main__":
    main()
