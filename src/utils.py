import os
import random
import logging
import yaml
import numpy as np
import torch

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(log_file: str = None):
    handlers = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


def log_gpu_memory(prefix: str = ""):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        logger.info(f"{prefix} GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")


class EarlyStopping:
    def __init__(self, patience: int = 3, mode: str = "min", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def save_checkpoint(model, tokenizer, save_dir: str, config: dict = None):
    os.makedirs(save_dir, exist_ok=True)
    if hasattr(model, "module"):
        model = model.module
    # For HuggingFace models
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(save_dir)
    else:
        torch.save(model.state_dict(), os.path.join(save_dir, "model.pt"))
    if tokenizer is not None:
        tokenizer.save_pretrained(save_dir)
    if config is not None:
        with open(os.path.join(save_dir, "config.yaml"), "w") as f:
            yaml.dump(config, f)
    logger.info(f"Checkpoint saved to {save_dir}")
