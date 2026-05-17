import torch
import torch.nn as nn
from collections import defaultdict
from model.faster_rcnn.lth import lth as MagnitudePruner

class FisherPruner(MagnitudePruner):
    def __init__(self, model, keep_percentage, num_rounds, late_reset_iter, module_list, class_weighted=False):
        super().__init__(model, keep_percentage, num_rounds, late_reset_iter, module_list)
        self.num_rounds = num_rounds
        self.keep_percentage = keep_percentage
        self.late_reset_iter = late_reset_iter
        self.class_weighted = class_weighted

        self._fisher_scores = {}
        self._fisher_accum = {}
        self._fisher_n = 0
        self._fisher_active = False
        
        self._class_counts  = defaultdict(float)

        self._rebuild_mask_with_inner_names(model)

    def _inner(self, model):
        if isinstance(model, nn.DataParallel):
            return model.module
        return model

    def _rebuild_mask_with_inner_names(self, model):
        inner = self._inner(model)
        self.mask = {}
        self.n_mask_dims = 0
        for name, param in inner.named_parameters():
            if self.check_modules(name) and param.requires_grad:
                self.mask[name] = torch.ones_like(param.data)
                self.n_mask_dims += param.numel()

    def start_fisher_accum(self, model):
        inner = self._inner(model)
        self._fisher_accum = {}
        for name, param in inner.named_parameters():
            if name in self.mask and param.requires_grad:
                self._fisher_accum[name] = torch.zeros_like(param.data)
        self._fisher_n = 0
        self._fisher_active = True
        self._class_counts.clear()
        
        if self.class_weighted:
            print(f"[Fisher Stabilization Toolkit] Class-Weighted accumulation started.")
        else:
            print(f"[Fisher Stabilization Toolkit] Standard accumulation started.")

    def step_fisher_accum(self, model, class_labels=None):
        if not self._fisher_active:
            return
            
        boost_factor = 1.0

        if self.class_weighted and class_labels is not None:
            for c in class_labels:
                if c > 0:
                    self._class_counts[int(c)] += 1.0
            
            seen_counts = list(self._class_counts.values())
            if len(seen_counts) > 0:
                mean_count = sum(seen_counts) / len(seen_counts)
                is_rare = any(self._class_counts[int(c)] < 0.5 * mean_count for c in class_labels if c > 0)

                if is_rare and mean_count > 50:
                    boost_factor = 2.5

        inner = self._inner(model)
        with torch.no_grad():
            for name, param in inner.named_parameters():
                if name in self._fisher_accum and param.grad is not None:
                    self._fisher_accum[name].add_(param.grad.data.pow(2) * boost_factor)
        self._fisher_n += 1

    def finalize_fisher_accum(self):
        if not self._fisher_active or self._fisher_n == 0:
            return

        fisher = {}
        for name, accum in self._fisher_accum.items():
            fisher[name] = accum / self._fisher_n

        self.set_fisher_scores(fisher)
        self._fisher_accum = {}
        self._fisher_active = False
        print(f"[Fisher Stabilization Toolkit] Finalized scores balanced over {self._fisher_n} steps.")

    def set_fisher_scores(self, fisher_scores: dict):
        self._fisher_scores = fisher_scores

    def generate_new_mask(self, model, cur_round):
        if not self._fisher_scores:
            return super().generate_new_mask(model, cur_round)

        inner = self._inner(model)
        importance_dict = {}
        for name, param in inner.named_parameters():
            if name in self._fisher_scores:
                fisher = self._fisher_scores[name].to(param.device)
                importance_dict[name] = fisher * param.data.pow(2)

        if self.num_rounds > 2:
            current_keep = self.keep_percentage ** (cur_round / (self.num_rounds - 1))
        else:
            current_keep = self.keep_percentage
            
        current_prune = 1.0 - current_keep

        all_names   = list(importance_dict.keys())
        flat_scores = torch.cat([importance_dict[n].flatten() for n in all_names])
        n_total     = flat_scores.numel()
        n_prune     = int(current_prune * n_total)

        _, sorted_idx = torch.sort(flat_scores)
        prune_idx     = sorted_idx[:n_prune]

        flat_mask = torch.ones(n_total, dtype=torch.float32, device=flat_scores.device)
        flat_mask[prune_idx] = 0.0

        MIN_KEEP_PERCENT = 0.02
        offset = 0
        
        for name in all_names:
            n = importance_dict[name].numel()
            layer_mask = flat_mask[offset:offset + n]

            if layer_mask.sum() / n < MIN_KEEP_PERCENT:
                layer_scores = importance_dict[name].flatten()
                n_keep_layer = max(1, int(n * MIN_KEEP_PERCENT))
                _, layer_sorted_idx = torch.sort(layer_scores, descending=True)

                layer_mask[layer_sorted_idx[:n_keep_layer]] = 1.0
                print(f"[Fisher Stabilization Toolkit] Anti-Collapse triggered for {name}. Revived {n_keep_layer} weights.")

            self.mask[name] = layer_mask.reshape(importance_dict[name].shape)
            offset += n

        self.apply_mask_inplace(model)
        return model

    def apply_mask_inplace(self, model):
        if not self.mask: return
        inner = self._inner(model)
        with torch.no_grad():
            for name, param in inner.named_parameters():
                if name in self.mask:
                    param.data.mul_(self.mask[name].to(param.device))

    def get_lth_stats(self):
        n_params = n_zeros = 0
        inner = self._inner(self.model)
        for name, param in inner.named_parameters():
            if name in self.mask:
                n_params += param.numel()
                n_zeros  += int((param.data == 0).sum().item())
        return f"[Fisher Stabilization Toolkit] Effective Sparsity: {n_zeros * 100.0 / max(1, n_params):.4f}%"