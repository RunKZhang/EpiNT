"""Single-process, full-pool EpiNT pretraining."""
import csv
from datetime import datetime
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

from .base import Base
from ..data.full_hdf5 import loaders, prepare_full_manifest, write_json
from ..utils.tools import seed_everything


class Pretrain(Base):
    def __init__(self, args):
        super().__init__(args)
        if min(args.max_epoch, args.interval, args.train_batch_size) < 1:
            raise ValueError("Epochs, validation interval and batch size must be positive")
        self.run_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.results_dir = Path(self._create_results_dir("Pretrain", self.run_name))
        project = ProjectConfiguration(project_dir=str(self.results_dir),
                                       automatic_checkpoint_naming=True, total_limit=1)
        self.accelerator = Accelerator(project_config=project, mixed_precision=args.mixed_precision)
        if self.accelerator.num_processes != 1:
            raise ValueError("Full-pool sampling requires one process")
        source = Path(args.pretrain_dataset)
        validation = source.with_name(source.stem + "_vali_keys.txt")
        self.manifest = prepare_full_manifest(source, validation, self.results_dir, args.seed)
        self.train_dataloader, self.val_dataloader = loaders(
            self.manifest, args.train_batch_size, args.num_workers, args.seed)
        write_json(self.results_dir / "config.json", vars(args))
        seed_everything(args.seed)
        self.model = self._build_model()
        self.optimizer = self._select_optimizer(self.model)
        self.lr_scheduler = self._init_lr_scheduler(args.lr_scheduler_type)
        # Accelerate must not pad or shard the final partial training batch.
        self.model, self.optimizer = self.accelerator.prepare(self.model, self.optimizer)
        print(f"Results: {self.results_dir}, batches/epoch: {len(self.train_dataloader)}")

    def train(self):
        steps = windows = updates = 0
        val_loss = 0.0
        with (self.results_dir / "metric.csv").open("w", newline="") as handle:
            metrics = csv.writer(handle)
            metrics.writerow(["Step", "Train Loss", "Validation Loss", "Learning Rate"])
            for epoch in range(self.args.max_epoch):
                self.model.train()
                for batch in self.train_dataloader:
                    self.optimizer.zero_grad()
                    _, loss = self.model(batch.to(self.accelerator.device))
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), self.args.max_norm)
                    lr = self.optimizer.param_groups[0]["lr"]
                    self.optimizer.step()
                    updates += int(not self.accelerator.optimizer_step_was_skipped)
                    self.lr_scheduler.step(cur_epoch=epoch, cur_step=steps)
                    windows += len(batch)
                    if steps and steps % self.args.interval == 0:
                        val_loss = self.validation()
                        print(f"Epoch {epoch + 1}, step {steps}, validation loss {val_loss:.6f}")
                        handle.flush()
                    metrics.writerow([steps, loss.item(), val_loss, lr])
                    steps += 1

        if (windows != self.manifest["budget"] * self.args.max_epoch or
                steps != len(self.train_dataloader) * self.args.max_epoch):
            raise RuntimeError("Incomplete training pool coverage")
        checkpoint = Path(self.accelerator.save_state())
        write_json(checkpoint / "budget_summary.json", {
            "condition": self.manifest["condition"], "manifest_id": self.manifest["identity"],
            "windows_per_epoch": self.manifest["budget"], "actual_windows": windows,
            "source_window_counts": self.manifest["source_window_counts"],
            "actual_batches": steps, "optimizer_updates": updates,
            "fp16_skipped_updates": steps - updates, "checkpoint_policy": "final_epoch",
        })
        self.accelerator.end_training()

    @torch.no_grad()
    def validation(self):
        self.model.eval()
        try:
            losses = [self.model(batch.to(self.accelerator.device))[1].item()
                      for batch in self.val_dataloader]
            if not losses:
                raise ValueError("No full validation batch per worker. Reduce batch size or workers.")
            return sum(losses) / len(losses)
        finally:
            self.model.train()
