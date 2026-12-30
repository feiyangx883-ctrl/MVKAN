"""Training and evaluation loops for MV-KAN."""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from sklearn.metrics import roc_auc_score
import sklearn.metrics as metrics
from tqdm import tqdm, trange

from molgraph.dataset import (
    generateDataLoader,
    getDataset,
    getNumberofSmiles,
    getPosWeight,
)
from molgraph.experiment import (
    get_cosine_schedule_with_warmup,
    set_device,
    set_experiment_name,
    set_logger_fold,
    set_seed,
)
from molgraph.fourier_alignment import pairwise_cosine_alignment_loss
from molgraph.graphmodel import load_model


class Trainer:
    def __init__(self, args):
        self.args = args
        self.seed = set_seed(args.seed)
        self.device = set_device(args)
        self.args.device = self.device
        self.log_folder_name, self.exp_name = set_experiment_name(args)
        torch.manual_seed(self.seed)
        self.file = args.file

        self.pos_weight = getattr(args, "pos_weight", None)
        if self.args.graphtask in ["classification", "multitask"] and self.pos_weight is None:
            self.pos_weight = self._compute_pos_weight()

    def _compute_pos_weight(self):
        try:
            datasets = getDataset(
                self.args.file,
                self.args.smiles,
                self.args.task,
                self.args.splitting,
            )
            return getPosWeight(datasets)
        except Exception as exc:
            print(f"Could not compute pos_weight ({exc}); using unweighted loss")
            return None

    def _build_task_loss(self):
        task = self.args.graphtask
        if task == "regression":
            return F.mse_loss
        if task == "classification":
            pos_weight = None
            if self.pos_weight is not None:
                pos_weight = torch.tensor(
                    [float(self.pos_weight)], dtype=torch.float32, device=self.device
                )
            return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        if task == "multitask":
            return None if self.pos_weight is not None else nn.BCEWithLogitsLoss()
        raise ValueError(f"Unsupported graphtask: {task}")

    def _pos_weight_tensor(self):
        if self.pos_weight is None:
            return None
        values = np.asarray(self.pos_weight, dtype=np.float32).reshape(-1)
        return torch.tensor(values, dtype=torch.float32, device=self.device)

    def _task_loss(self, out, y, loss_fn, pos_weight_tensor):
        task = self.args.graphtask
        if task == "regression":
            out_flat = out.view(-1)
            y_flat = y.view(-1).to(out_flat.dtype)
            return F.mse_loss(out_flat, y_flat)

        if task == "classification":
            out_flat = out.view(-1) if out.dim() == 2 and out.size(1) == 1 else out
            y_flat = y.view(-1).to(out_flat.dtype)
            return loss_fn(out_flat, y_flat)

        # Multi-task BCE with optional per-task positive weights.
        if out.dim() == 2 and y.dim() == 2:
            mask = ~torch.isnan(y)
            if mask.sum() == 0:
                return None
            if pos_weight_tensor is None:
                return F.binary_cross_entropy_with_logits(
                    out[mask], y[mask].to(out.dtype), reduction="mean"
                )
            y_masked = y[mask].to(out.dtype)
            out_masked = out[mask]
            if pos_weight_tensor.numel() == 1:
                weights = pos_weight_tensor.expand_as(out_masked)
            else:
                weights = (
                    pos_weight_tensor.view(1, -1).expand_as(out)[mask]
                )
            max_val = torch.clamp(out_masked, min=0)
            loss = (
                out_masked - out_masked * y_masked + max_val
                + ((-max_val).exp() + (-out_masked - max_val).exp()).log()
            )
            loss = torch.where(y_masked == 1, loss * weights, loss)
            return loss.mean()

        out_flat = out.view(-1)
        y_flat = y.view(-1).to(out_flat.dtype)
        if loss_fn is not None:
            return loss_fn(out_flat, y_flat)
        return F.binary_cross_entropy_with_logits(
            out_flat,
            y_flat,
            pos_weight=(
                pos_weight_tensor
                if pos_weight_tensor is not None and pos_weight_tensor.numel() == 1
                else None
            ),
            reduction="mean",
        )

    def _forward_train(self, data, fold_number):
        if self.args.align_mode != "none":
            return self.model(
                data, fold_number=fold_number, return_aux=True
            )
        return self.model(data, fold_number=fold_number), None

    def _add_auxiliary_losses(self, task_loss, aux):
        align_value = None
        if aux is not None and self.args.align_mode != "none":
            key = (
                "tokens"
                if self.args.align_loss_on == "refined"
                else "projected_tokens"
            )
            tokens = aux.get(key)
            if tokens is not None:
                align_value = pairwise_cosine_alignment_loss(tokens)
                if self.args.lambda_align > 0:
                    task_loss = task_loss + self.args.lambda_align * align_value

        if self.args.lambda_kan_reg > 0:
            regularizers = [
                module.compute_regularization_loss()
                for module in self.model.modules()
                if hasattr(module, "compute_regularization_loss")
            ]
            if regularizers:
                task_loss = task_loss + self.args.lambda_kan_reg * torch.stack(
                    regularizers
                ).sum()
        return task_loss, align_value

    def _validation_metrics(self, loader, loss_fn, pos_weight_tensor):
        if self.args.graphtask == "regression":
            return self.eval_regression(loader, loss_fn)
        if self.args.graphtask == "classification":
            return self.eval_classification(loader, loss_fn)
        return self.eval_multitask(loader, pos_weight_tensor)

    def train(self):
        task = self.args.graphtask
        if task not in ["regression", "classification", "multitask"]:
            raise ValueError(f"Unsupported graphtask: {task}")

        if task == "regression":
            overall_results = {"val_rmse": [], "test_rmse": [], "test_r2": []}
        elif task == "classification":
            overall_results = {
                "val_auc": [],
                "test_auc": [],
                "test_acc": [],
            }
        else:
            overall_results = {
                "val_auc": [],
                "test_auc": [],
                "test_auc_per_task": [],
            }

        loss_fn = self._build_task_loss()
        pos_weight_tensor = (
            self._pos_weight_tensor() if task == "multitask" else None
        )

        for fold_number in tqdm(range(self.args.fold), desc="Training"):
            logger = set_logger_fold(
                self.log_folder_name, self.exp_name, self.seed, fold_number
            )
            (
                train_loader,
                val_loader,
                test_loader,
                _,
                _,
                _,
            ) = generateDataLoader(
                self.file, self.args.batch_size, self.seed, fold_number
            )

            self.model = load_model(
                self.args, fold_number=fold_number
            ).to(self.device)
            if task == "regression":
                self.optimizer = torch.optim.RMSprop(
                    self.model.parameters(),
                    lr=self.args.lr,
                    weight_decay=self.args.weight_decay,
                )
            else:
                self.optimizer = torch.optim.Adam(
                    self.model.parameters(),
                    lr=self.args.lr,
                    weight_decay=self.args.weight_decay,
                )
            if self.args.lr_schedule:
                self.scheduler = get_cosine_schedule_with_warmup(
                    self.optimizer,
                    self.args.patience * len(train_loader),
                    self.args.num_epochs * len(train_loader),
                )

            best_metric = float("inf") if task == "regression" else -float("inf")
            best_epoch = -1
            best_loss = float("inf")
            patience = 0
            start_time = time.perf_counter()
            checkpoint_path = (
                f"./dataset/{self.log_folder_name}/checkpoints/"
                f"experiment-{self.exp_name}_fold-{fold_number}_"
                f"seed-{self.seed}_best-model.pth"
            )

            for epoch in trange(
                0, self.args.num_epochs, desc=f"[Fold {fold_number}]", position=1
            ):
                self.model.train()
                total_loss = 0.0
                total_align = 0.0
                align_samples = 0

                for data in train_loader:
                    data = data.to(self.device)
                    out, aux = self._forward_train(data, fold_number)
                    task_loss = self._task_loss(
                        out, data.y, loss_fn, pos_weight_tensor
                    )
                    if task_loss is None:
                        continue
                    loss, align_value = self._add_auxiliary_losses(
                        task_loss, aux
                    )

                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.args.grad_norm
                    )
                    self.optimizer.step()
                    if self.args.lr_schedule:
                        self.scheduler.step()

                    num_smiles = getNumberofSmiles(data)
                    total_loss += loss.item() * num_smiles
                    if align_value is not None:
                        total_align += align_value.item() * num_smiles
                        align_samples += num_smiles

                epoch_loss = total_loss / len(train_loader.dataset)
                epoch_align = (
                    total_align / align_samples if align_samples else None
                )

                if task == "regression":
                    val_metric, val_loss, val_extra = self.eval_regression(
                        val_loader, loss_fn
                    )
                    improved = val_metric < best_metric
                    metric_name = "ValRMSE"
                elif task == "classification":
                    val_acc, val_loss, val_metric = self.eval_classification(
                        val_loader, loss_fn
                    )
                    improved = val_metric > best_metric
                    metric_name = "ValAUC"
                    val_extra = val_acc
                else:
                    val_metric, val_loss, val_extra = self.eval_multitask(
                        val_loader, pos_weight_tensor
                    )
                    improved = val_metric > best_metric
                    metric_name = "ValAUC"

                if improved:
                    best_metric = val_metric
                    best_loss = val_loss
                    best_epoch = epoch
                    patience = 0
                    torch.save(self.model.state_dict(), checkpoint_path)
                else:
                    patience += 1

                align_text = (
                    f", AlignLoss: {epoch_align:.4f}"
                    if epoch_align is not None else ""
                )
                if task == "regression":
                    extra_text = f", ValR2: {val_extra:.4f}"
                elif task == "classification":
                    extra_text = f", ValACC: {val_extra:.4f}"
                else:
                    extra_text = ""
                logger.log(
                    f"[Val: Fold {fold_number}-Epoch {epoch}] "
                    f"TrainLoss: {epoch_loss:.4f}{align_text}, "
                    f"ValLoss: {val_loss:.4f}, {metric_name}: {val_metric:.4f}"
                    f"{extra_text} // Best {metric_name}: {best_metric:.4f}, "
                    f"Best ValLoss: {best_loss:.4f}, at Epoch: {best_epoch}"
                )
                if patience > self.args.patience:
                    break

            self.model.load_state_dict(
                torch.load(checkpoint_path, map_location=self.device)
            )
            elapsed = time.perf_counter() - start_time
            results_file = (
                f"./dataset/{self.log_folder_name}/results/"
                f"{self.exp_name}-results.txt"
            )

            if task == "regression":
                test_rmse, test_loss, test_r2 = self.eval_regression(
                    test_loader, loss_fn
                )
                overall_results["val_rmse"].append(best_metric)
                overall_results["test_rmse"].append(test_rmse)
                overall_results["test_r2"].append(test_r2)
                logger.log(
                    f"[Test: Fold {fold_number}] TestLoss: {test_loss:.4f}, "
                    f"RMSE: {test_rmse:.4f}, R2: {test_r2:.4f}, "
                    f"Time: {elapsed:.2f}s"
                )
                with open(results_file, "a", encoding="utf-8") as handle:
                    handle.write(
                        f"[FOLD {fold_number}] {self.seed}: "
                        f"BEST ValRMSE: {best_metric:.4f} // "
                        f"TestLoss: {test_loss:.4f}, "
                        f"RMSE: {test_rmse:.4f}, R2: {test_r2:.4f}\n"
                    )
                print(
                    f"Fold {fold_number}: Test RMSE {test_rmse:.4f}, "
                    f"R2 {test_r2:.4f}"
                )

            elif task == "classification":
                test_acc, test_loss, test_auc = self.eval_classification(
                    test_loader, loss_fn
                )
                overall_results["val_auc"].append(best_metric)
                overall_results["test_auc"].append(test_auc)
                overall_results["test_acc"].append(test_acc)
                logger.log(
                    f"[Test: Fold {fold_number}] TestLoss: {test_loss:.4f}, "
                    f"AUC: {test_auc:.4f}, ACC: {test_acc:.4f}, "
                    f"Time: {elapsed:.2f}s"
                )
                with open(results_file, "a", encoding="utf-8") as handle:
                    handle.write(
                        f"[FOLD {fold_number}] {self.seed}: "
                        f"BEST ValAUC: {best_metric:.4f} // "
                        f"TestLoss: {test_loss:.4f}, "
                        f"AUC: {test_auc:.4f}, ACC: {test_acc:.4f}\n"
                    )
                print(
                    f"Fold {fold_number}: Test AUC {test_auc:.4f}, "
                    f"ACC {test_acc:.4f}"
                )

            else:
                test_auc, test_loss, test_auc_per_task = self.eval_multitask(
                    test_loader, pos_weight_tensor
                )
                overall_results["val_auc"].append(best_metric)
                overall_results["test_auc"].append(test_auc)
                overall_results["test_auc_per_task"].append(test_auc_per_task)
                logger.log(
                    f"[Test: Fold {fold_number}] TestLoss: {test_loss:.4f}, "
                    f"AUC: {test_auc:.4f}, Time: {elapsed:.2f}s"
                )
                with open(results_file, "a", encoding="utf-8") as handle:
                    handle.write(
                        f"[FOLD {fold_number}] {self.seed}: "
                        f"BEST ValAUC: {best_metric:.4f} // "
                        f"TestLoss: {test_loss:.4f}, AUC: {test_auc:.4f}\n"
                    )
                print(f"Fold {fold_number}: Test AUC {test_auc:.4f}")

        final_file = (
            f"./dataset/{self.log_folder_name}/results/"
            f"{self.exp_name}-final.txt"
        )
        with open(final_file, "a", encoding="utf-8") as handle:
            if task == "regression":
                handle.write(
                    f"{self.seed}: "
                    f"ValRMSE: {np.mean(overall_results['val_rmse']):.4f} "
                    f"+/- {np.std(overall_results['val_rmse']):.4f}, "
                    f"TestRMSE: {np.mean(overall_results['test_rmse']):.4f} "
                    f"+/- {np.std(overall_results['test_rmse']):.4f}, "
                    f"TestR2: {np.mean(overall_results['test_r2']):.4f} "
                    f"+/- {np.std(overall_results['test_r2']):.4f}\n"
                )
            elif task == "classification":
                handle.write(
                    f"{self.seed}: "
                    f"ValAUC: {np.mean(overall_results['val_auc']):.4f} "
                    f"+/- {np.std(overall_results['val_auc']):.4f}, "
                    f"TestAUC: {np.mean(overall_results['test_auc']):.4f} "
                    f"+/- {np.std(overall_results['test_auc']):.4f}, "
                    f"TestACC: {np.mean(overall_results['test_acc']):.4f} "
                    f"+/- {np.std(overall_results['test_acc']):.4f}\n"
                )
            else:
                handle.write(
                    f"{self.seed}: "
                    f"ValAUC: {np.mean(overall_results['val_auc']):.4f} "
                    f"+/- {np.std(overall_results['val_auc']):.4f}, "
                    f"TestAUC: {np.mean(overall_results['test_auc']):.4f} "
                    f"+/- {np.std(overall_results['test_auc']):.4f}\n"
                )

        if task == "multitask" and overall_results["test_auc_per_task"]:
            per_task = np.asarray(
                overall_results["test_auc_per_task"], dtype=float
            )
            task_file = (
                f"./dataset/{self.log_folder_name}/results/"
                f"{self.exp_name}-task-wise.txt"
            )
            with open(task_file, "w", encoding="utf-8") as handle:
                handle.write(f"Seed: {self.seed}\n")
                handle.write(
                    f"Overall Test AUC: "
                    f"{np.mean(overall_results['test_auc']):.4f} "
                    f"+/- {np.std(overall_results['test_auc']):.4f}\n\n"
                )
                handle.write("Per-Task Test AUC:\n")
                for index, (mean_auc, std_auc) in enumerate(
                    zip(per_task.mean(axis=0), per_task.std(axis=0))
                ):
                    handle.write(
                        f"Task {index}: {mean_auc:.4f} +/- {std_auc:.4f}\n"
                    )
        return overall_results

    def eval_regression(self, loader, loss_fn):
        self.model.eval()
        with torch.no_grad():
            loss = 0.0
            y_test, y_pred = [], []
            for data in loader:
                data = data.to(self.device)
                out = self.model(data)
                out_flat = out.view(-1)
                y_flat = data.y.view(-1).to(out_flat.dtype)
                loss += loss_fn(out_flat, y_flat).item() * getNumberofSmiles(data)
                y_test.append(y_flat.detach())
                y_pred.append(out_flat.detach())
            y_test = torch.squeeze(torch.cat(y_test, dim=0))
            y_pred = torch.squeeze(torch.cat(y_pred, dim=0))
            final_loss = loss / len(loader.dataset)
            rmse = math.sqrt(final_loss)
            r2 = r2_score(y_test.cpu(), y_pred.cpu())
        return rmse, final_loss, r2

    def eval_classification(self, loader, loss_fn):
        self.model.eval()
        with torch.no_grad():
            correct = 0.0
            loss = 0.0
            y_test, y_pred = [], []
            for data in loader:
                data = data.to(self.device)
                out = self.model(data)
                probs = torch.sigmoid(out)
                pred = probs.view(-1) if probs.dim() == 2 and probs.size(1) == 1 else probs
                pred_round = pred > 0.5
                correct += pred_round.eq(data.y.view(-1)).sum().item()
                out_flat = out.view(-1) if out.dim() == 2 and out.size(1) == 1 else out
                y_flat = data.y.view(-1).to(out_flat.dtype)
                loss += loss_fn(out_flat, y_flat).item() * getNumberofSmiles(data)
                y_test.append(data.y.view(-1).detach())
                y_pred.append(pred.detach())
            y_test = torch.squeeze(torch.cat(y_test, dim=0))
            y_pred = torch.squeeze(torch.cat(y_pred, dim=0))
            acc = correct / len(loader.dataset)
            final_loss = loss / len(loader.dataset)
            fpr, tpr, _ = metrics.roc_curve(y_test.cpu(), y_pred.cpu())
            auc = metrics.auc(fpr, tpr)
        return acc, final_loss, auc

    def eval_multitask(self, loader, pos_weight=None):
        self.model.eval()
        total_loss = 0.0
        all_predictions, all_labels = [], []
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                out = self.model(data)
                if out.dim() == 2 and data.y.dim() == 2:
                    all_predictions.append(out.cpu())
                    all_labels.append(data.y.cpu())
                    mask = ~torch.isnan(data.y)
                    if mask.sum() == 0:
                        continue
                    if pos_weight is not None and pos_weight.numel() > 1:
                        y_masked = data.y[mask].to(out.dtype)
                        out_masked = out[mask]
                        batch_size, num_tasks = data.y.shape
                        pos_weight_full = pos_weight.view(1, -1).expand(
                            batch_size, num_tasks
                        )
                        weights = pos_weight_full[mask]
                        max_val = torch.clamp(out_masked, min=0)
                        loss = (
                            out_masked - out_masked * y_masked + max_val
                            + ((-max_val).exp() + (-out_masked - max_val).exp()).log()
                        )
                        loss = torch.where(y_masked == 1, loss * weights, loss).mean()
                    else:
                        loss = F.binary_cross_entropy_with_logits(
                            out[mask],
                            data.y[mask].to(out.dtype),
                            pos_weight=(
                                pos_weight
                                if pos_weight is not None and pos_weight.numel() == 1
                                else None
                            ),
                            reduction="mean",
                        )
                    total_loss += loss.item() * getNumberofSmiles(data)
                else:
                    all_predictions.append(out.cpu().view(-1, 1))
                    all_labels.append(data.y.cpu().view(-1, 1))
                    out_flat = out.view(-1)
                    y_flat = data.y.view(-1).to(out_flat.dtype)
                    loss = F.binary_cross_entropy_with_logits(
                        out_flat,
                        y_flat,
                        pos_weight=(
                            pos_weight
                            if pos_weight is not None and pos_weight.numel() == 1
                            else None
                        ),
                        reduction="mean",
                    )
                    total_loss += loss.item() * getNumberofSmiles(data)

        all_predictions = torch.cat(all_predictions, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        all_probs = torch.sigmoid(all_predictions)
        avg_loss = total_loss / len(loader.dataset)
        num_tasks = all_labels.shape[1] if all_labels.dim() > 1 else 1
        auc_per_task = []
        for task_idx in range(num_tasks):
            task_labels = all_labels[:, task_idx] if num_tasks > 1 else all_labels
            task_probs = all_probs[:, task_idx] if num_tasks > 1 else all_probs
            valid_mask = ~torch.isnan(task_labels)
            task_labels_clean = task_labels[valid_mask].numpy()
            task_probs_clean = task_probs[valid_mask].numpy()
            if len(task_labels_clean) > 0 and len(np.unique(task_labels_clean)) > 1:
                auc_per_task.append(
                    roc_auc_score(task_labels_clean, task_probs_clean)
                )
            else:
                auc_per_task.append(np.nan)
        auc_array = np.asarray(auc_per_task, dtype=float)
        valid_auc = auc_array[~np.isnan(auc_array)]
        avg_auc = float(valid_auc.mean()) if len(valid_auc) else 0.0
        return avg_auc, avg_loss, auc_per_task
