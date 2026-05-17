"""
FISHER + KULLBACK LEIBLER MASK PRUNING CODE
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
        self.create_kl_score_buffers(self.model)
        self.alpha_kl = 0.01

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

    # FOR LTH 
    def create_mask(self, model):
        self.mask = {}
        self.n_mask_dims = 0
        for name, param in model.named_parameters():
            if self.check_modules(name):
                self.mask[name] = torch.ones_like(param)
                self.n_mask_dims += param.numel()
 
    def create_fisher_buffers(self, model):
        self.fisher = {}
        for name, param in model.named_parameters():
            if self.check_modules(name):
                self.fisher[name] = torch.zeros_like(param)

    def reset_fisher(self):
        for name in self.fisher:
            self.fisher[name].zero_()

    def update_fisher_from_grads(self, model):
        for name, param in model.named_parameters():
            if name in self.fisher and param.grad is not None:
                self.fisher[name] += param.grad.detach() ** 2

    def normalize_fisher(self, n_batches):
        for name in self.fisher:
            self.fisher[name] /= max(1, n_batches)
    
    def fisher_score(self, name, param):
        return (param.detach() ** 2) * self.fisher[name]

    def create_kl_score_buffers(self, model):
        self.kl_score = {}
        for name, param in model.named_parameters():
            if self.check_modules(name):
                self.kl_score[name] = torch.zeros_like(param)
                
    def reset_kl_score(self):
        for name in self.kl_score:
            self.kl_score[name].zero_()

    def update_kl_score_from_grads(self, model):
        for name, param in model.named_parameters():
            if name in self.kl_score and param.grad is not None:
                self.kl_score[name] += (param.detach() * param.grad.detach()) ** 2
                #self.kl_score[name] += param.detach().abs() * param.grad.detach().abs() # For 
    
    def normalize_kl_score(self, n_batches):
        for name in self.kl_score:
            self.kl_score[name] /= max(1, n_batches)
    
    def apply_mask(self, model):
        new_state_dict = model.state_dict()
        for name in model.state_dict():
            if name in self.mask:
                new_state_dict[name] = model.state_dict()[name]*self.mask[name]
        model.load_state_dict(new_state_dict)
        self.model = model
        return model

    # MASK
    def generate_new_mask(self, model, pruning_round):
        new_mask = self.mask
    
        fisher_scores = {}
        kl_scores = {}
    
        fisher_vecs = []
        kl_vecs = []
    
        # Fisher and KL scores
        for name, param in model.named_parameters():
            if name in new_mask:
                f_score = self.fisher_score(name, param).detach().clone()
    
                if hasattr(self, "kl_score") and name in self.kl_score:
                    k_score = self.kl_score[name].detach().clone()
                else:
                    k_score = torch.zeros_like(f_score)
    
                f_score[torch.isnan(f_score)] = 0.0
                k_score[torch.isnan(k_score)] = 0.0
    
                f_score[torch.isinf(f_score)] = 0.0
                k_score[torch.isinf(k_score)] = 0.0
    
                fisher_scores[name] = f_score
                kl_scores[name] = k_score
    
                fisher_vecs.append(f_score.reshape(-1))
                kl_vecs.append(k_score.reshape(-1))
    
        fisher_all = torch.cat(fisher_vecs)
        kl_all = torch.cat(kl_vecs)
    

        # normalize Fisher and KL 
        fisher_scale = fisher_all[fisher_all > 0].mean()
        kl_scale = kl_all[kl_all > 0].mean()
    
        if torch.isnan(fisher_scale) or fisher_scale <= 0:
            fisher_scale = torch.tensor(1.0, device=fisher_all.device)
    
        if torch.isnan(kl_scale) or kl_scale <= 0:
            kl_scale = torch.tensor(1.0, device=kl_all.device)
    
        print("fisher_scale:", fisher_scale.item())
        print("kl_scale:", kl_scale.item())
        print("alpha_kl:", self.alpha_kl)
    
        # build combined global score vector
        score_vec = torch.zeros(self.n_mask_dims).to(list(new_mask.values())[0])
    
        start_ind = 0
        for name, param in model.named_parameters():
            if name in new_mask:
                f_score = fisher_scores[name]
                k_score = kl_scores[name]
                
                f_scale = f_score[f_score > 0].mean()
                k_scale = k_score[k_score > 0].mean()
                
                if torch.isnan(f_scale) or f_scale <= 0:
                    f_scale = torch.tensor(1.0, device=f_score.device)
                
                if torch.isnan(k_scale) or k_scale <= 0:
                    k_scale = torch.tensor(1.0, device=k_score.device)
                
                f_score = f_score / (f_scale + 1e-8)
                k_score = k_score / (k_scale + 1e-8)
                
                k_score = torch.clamp(k_score, max=10.0)
                
                score = f_score + self.alpha_kl * k_score
    
                # already-pruned weights must stay pruned
                score = score.clone()
                score[new_mask[name] == 0] = -float("inf")
    
                score[torch.isnan(score)] = -float("inf")
    
                score_vec[start_ind:start_ind + param.numel()] = score.reshape(-1)
                start_ind += param.numel()
    
        cur_keep_percentage = self.keep_percentage ** (pruning_round / (self.n_rounds - 1))
        k = max(1, int(cur_keep_percentage * self.n_mask_dims))
    
        self.thresh = torch.topk(score_vec, k, sorted=True)[0][-1]
    
        print("Combined threshold:", self.thresh.item())
        print("score min:", score_vec.min().item())
        print("score max:", score_vec.max().item())
        print("num -inf:", torch.isneginf(score_vec).sum().item())
        print("num zero:", torch.sum(score_vec == 0).item())
    
        # final mask
        new_state_dict = model.state_dict()
    
        for name in model.state_dict():
            if name in new_mask:
                param = model.state_dict()[name]
    
                f_score = fisher_scores[name]
                k_score = kl_scores[name]
                
                f_scale = f_score[f_score > 0].mean()
                k_scale = k_score[k_score > 0].mean()
                
                if torch.isnan(f_scale) or f_scale <= 0:
                    f_scale = torch.tensor(1.0, device=f_score.device)
                
                if torch.isnan(k_scale) or k_scale <= 0:
                    k_scale = torch.tensor(1.0, device=k_score.device)
                
                f_score = f_score / (f_scale + 1e-8)
                k_score = k_score / (k_scale + 1e-8)
                
                
                k_score = torch.clamp(k_score, max=10.0)
                
                score = f_score + self.alpha_kl * k_score
    
                score = score.clone()
                score[new_mask[name] == 0] = -float("inf")
                score[torch.isnan(score)] = -float("inf")
    
                mask_val = new_mask[name]
                mask_val[score < self.thresh] = 0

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
                
                    print(f"[CAP] {name}: capped to {max_sparsity*100:.1f}% sparsity")
                
                
                new_mask[name] = mask_val
                new_state_dict[name] = param * mask_val
    
        self.mask = new_mask
        model.load_state_dict(new_state_dict)
        self.model = model
    
        return model    
   
    
    # This code use ONE-SHOT 
    def generate_new_mask_layerwise(self, model, pruning_round):
        new_mask = self.mask
    
        cur_keep_percentage = self.keep_percentage ** (pruning_round / (self.n_rounds - 1))
        self.n_zeros = 0
        new_state_dict = model.state_dict()
        self.thresh = {}
    
        for name in model.state_dict():
            if name in new_mask:
                param = model.state_dict()[name]
                score = self.fisher_score(name, param)
    
                k = max(1, int(cur_keep_percentage * param.numel()))
                self.thresh[name] = torch.topk(score.reshape(-1), k, sorted=True)[0][-1]
    
                mask_val = new_mask[name]
                mask_val[score < self.thresh[name]] = 0
    
                new_mask[name] = mask_val
                new_state_dict[name] = param * mask_val
    
        self.mask = new_mask
        model.load_state_dict(new_state_dict)
        self.model = model
        return model
        
    def get_lth_stats(self):
        n_params = 0
        n_zeros = 0
        for name, param in self.model.named_parameters():
            if name in self.mask:
                n_params += param.numel()
                n_zeros += torch.sum(torch.abs(param)==0.0).item()
        if not isinstance(self.thresh, dict):
            print_str = f'Percentile threshold: {self.thresh:.4f}, Number of model weights: {n_params:1.2E}, percentage pruned: {n_zeros*100.0/n_params:.4f}% '
        else:
            print_str = f'Number of model weights: {n_params:1.2E}, percentage pruned: {n_zeros*100.0/n_params:.4f}% '
        return print_str
