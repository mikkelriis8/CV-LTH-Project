"""
FISHER + KULLBACK LEIBLER FINETUNING CODE
"""
import torch
import numpy as np

class lth:
    def __init__(self, model, keep_percentage, n_rounds, late_reset_iter, module_list):
        self.model = model
        self.keep_percentage = keep_percentage
        self.n_rounds = n_rounds
        self.late_reset_iter = late_reset_iter
        self.thresh = 0.0
        self.n_zeros = 0
        self.module_list = module_list
        self.create_mask(self.model)
        print(self.get_lth_stats())
        self.init_state_dict = None
        self.init_opt_state_dict = None
        self.create_fisher_buffers(self.model)


    def check_modules(self, name):
        # (base_conv|top_conv|rpn_conv|top_fc|rpn_fc|downsample|bn)
        condition = False
        checklist = [['base','conv','weight'],\
                     ['top','conv','weight'],\
                     ['RPN','Conv','weight'],\
                     ['RCNN','cls','weight'],\
                     ['RCNN','bbox','weight'],\
                     ['RPN','cls','weight'],\
                     ['RPN','bbox','weight'],\
                     ['downsample','weight'],\
                     ['bn','weight']]
        map_dict = {0:[0],1:[1],2:[2],3:[3,4],4:[5,6],5:[7],6:[8]}
        for i in range(7):
            if self.module_list[i] == '0':
                continue
            for j in map_dict[i]:
                condition = condition or np.bitwise_and.reduce(np.array([check in name for check in checklist[j]]))
        return condition

    def create_mask(self, model):
        self.mask = {}
        self.n_mask_dims = 0

        for name, param in model.named_parameters():
            if self.check_modules(name):
                self.mask[name] = torch.ones_like(param.detach())
                self.n_mask_dims += param.numel()

    def create_fisher_buffers(self, model):
        self.fisher = {}

        for name, param in model.named_parameters():
            if self.check_modules(name):
                self.fisher[name] = torch.zeros_like(param.detach())

    def reset_fisher(self):
        for name in self.fisher:
            self.fisher[name].zero_()

    def update_fisher_from_grads(self, model):
        for name, param in model.named_parameters():
            if name in self.fisher and param.grad is not None:
                self.fisher[name] += param.grad.detach().pow(2)

    def normalize_fisher(self, n_batches):
        denom = max(1, n_batches)

        for name in self.fisher:
            self.fisher[name] /= denom

    def fisher_score(self, name, param):
        return param.detach().pow(2) * self.fisher[name].to(param.device)

    def apply_mask(self, model):
        state_dict = model.state_dict()

        for name in state_dict:
            if name in self.mask:
                state_dict[name] = state_dict[name] * self.mask[name].to(state_dict[name].device)

        model.load_state_dict(state_dict)
        self.model = model

        return model

    def generate_new_mask(self, model, pruning_round):

        new_mask = self.mask

        device = next(iter(new_mask.values())).device
        score_vec = torch.empty(self.n_mask_dims, device=device)

        start_ind = 0

        for name, param in model.named_parameters():
            if name in new_mask:
                score = self.fisher_score(name, param).detach().clone()

                score[torch.isnan(score)] = 0.0
                score[torch.isinf(score)] = 0.0

                # Already-pruned weights must stay pruned
                score[new_mask[name].to(score.device) == 0] = -float("inf")

                n = param.numel()
                score_vec[start_ind:start_ind + n] = score.reshape(-1)
                start_ind += n

        cur_keep_percentage = self.keep_percentage ** (pruning_round / (self.n_rounds - 1))
        k = max(1, int(cur_keep_percentage * self.n_mask_dims))

        self.thresh = torch.topk(score_vec, k, sorted=True)[0][-1]

        print("Fisher threshold:", self.thresh.item())
        print("score min:", score_vec.min().item())
        print("score max:", score_vec.max().item())
        print("num -inf:", torch.isneginf(score_vec).sum().item())
        print("num zero:", torch.sum(score_vec == 0).item())
        print("current keep percentage:", cur_keep_percentage)

        state_dict = model.state_dict()

        for name in state_dict:
            if name in new_mask:
                param = state_dict[name]

                score = self.fisher_score(name, param).detach().clone()

                score[torch.isnan(score)] = 0.0
                score[torch.isinf(score)] = 0.0
                score[new_mask[name].to(score.device) == 0] = -float("inf")

                mask_val = new_mask[name].to(score.device).clone()
                mask_val[score < self.thresh] = 0.0

                max_sparsity = 0.97
                current_sparsity = (mask_val == 0).float().mean().item()
                
                if current_sparsity > max_sparsity:
                    flat_score = score.reshape(-1)
                
                    n_keep = int((1.0 - max_sparsity) * flat_score.numel())
                    n_keep = max(1, n_keep)
                
                    topk_idx = torch.topk(flat_score, n_keep, largest=True)[1]
                
                    flat_mask = torch.zeros_like(flat_score)
                    flat_mask[topk_idx] = 1.0
                
                    mask_val = flat_mask.reshape_as(score)
                
                    print(f"[CAP] {name}: capped to {max_sparsity * 100:.1f}% sparsity")
                
                new_mask[name] = mask_val.detach()
                state_dict[name] = param * mask_val.to(param.device)

        self.mask = new_mask
        model.load_state_dict(state_dict)
        self.model = model

        return model

    def get_lth_stats(self):
        n_params = 0
        n_zeros = 0

        for name, param in self.model.named_parameters():
            if name in self.mask:
                n_params += param.numel()
                n_zeros += torch.sum(param.detach() == 0.0).item()

        sparsity = n_zeros * 100.0 / max(1, n_params)

        if not isinstance(self.thresh, dict):
            return (
                f"Percentile threshold: {self.thresh}, "
                f"Number of model weights: {n_params:1.2E}, "
                f"percentage pruned: {sparsity:.4f}%"
            )

        return (
            f"Number of model weights: {n_params:1.2E}, "
            f"percentage pruned: {sparsity:.4f}%"
        )

