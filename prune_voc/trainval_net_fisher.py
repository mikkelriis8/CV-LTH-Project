from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import numpy as np
import argparse
import time
import warnings
warnings.filterwarnings("ignore")

import torch
from torch.autograd import Variable
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data.sampler import Sampler

from roi_data_layer.roidb import combined_roidb
from roi_data_layer.roibatchLoader import roibatchLoader
from model.utils.config import cfg, cfg_from_file, cfg_from_list
from model.utils.net_utils import (adjust_learning_rate, warmup_learning_rate,
                                    save_checkpoint)
from model.faster_rcnn.resnet import resnet
from fisher_pruner import FisherPruner


def parse_args():
    parser = argparse.ArgumentParser(description='Train Faster R-CNN with Fisher-KL pruning (v2)')
    parser.add_argument('--dataset', default='pascal_voc', type=str)
    parser.add_argument('--net', default='res18', type=str)
    parser.add_argument('--start_epoch', default=1, type=int)
    parser.add_argument('--epochs', dest='max_epochs', default=12, type=int)
    parser.add_argument('--disp_interval', default=100, type=int)
    parser.add_argument('--save_dir', default='models', type=str)
    parser.add_argument('--nw', dest='num_workers', default=0, type=int)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--ls', dest='large_scale', action='store_true')
    parser.add_argument('--mGPUs', action='store_true')
    parser.add_argument('--bs', dest='batch_size', default=1, type=int)
    parser.add_argument('--cag', dest='class_agnostic', action='store_true')
    parser.add_argument('--rs', dest='random_seed', default=0, type=int)
    parser.add_argument('--o', dest='optimizer', default='sgd', type=str)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--lr_decay_step', default=5, type=int)
    parser.add_argument('--lr_decay_gamma', default=0.1, type=float)
    parser.add_argument('--lr_warmup', default=0, type=int)
    parser.add_argument('--kp', dest='keep_percentage', default=1.0, type=float)
    parser.add_argument('--nr', dest='num_rounds', default=1, type=int)
    parser.add_argument('--lri', dest='late_reset_iter', default=0, type=int)
    parser.add_argument('--ml', dest='module_list', default='0000000', type=str)
    parser.add_argument('--layerwise', action='store_true')
    parser.add_argument('--resume_dir', type=str, default='')
    parser.add_argument('--class_weighted', action='store_true')
    parser.add_argument('--fisher_batches', default=200, type=int)
    parser.add_argument('--no_fisher_toolkit', action='store_true')
    parser.add_argument('--fisher_cls_only', action='store_true', default=True)
    parser.add_argument('--no_fisher_cls_only', dest='fisher_cls_only', action='store_false')
    parser.add_argument('--s', dest='session', default=1, type=int)
    parser.add_argument('--use_tfb', dest='use_tfboard', action='store_true')
    return parser.parse_args()


class sampler(Sampler):
    def __init__(self, train_size, batch_size):
        self.num_data = train_size
        self.num_per_batch = int(train_size / batch_size)
        self.batch_size = batch_size
        self.range = torch.arange(0, batch_size).view(1, batch_size).long()
        self.leftover_flag = False
        if train_size % batch_size:
            self.leftover = torch.arange(self.num_per_batch * batch_size, train_size).long()
            self.leftover_flag = True

    def __iter__(self):
        rand_num = torch.randperm(self.num_per_batch).view(-1, 1) * self.batch_size
        self.rand_num = rand_num.expand(self.num_per_batch, self.batch_size) + self.range
        self.rand_num_view = self.rand_num.view(-1)
        if self.leftover_flag:
            self.rand_num_view = torch.cat((self.rand_num_view, self.leftover), 0)
        return iter(self.rand_num_view)

    def __len__(self):
        return self.num_data


if __name__ == '__main__':
    args = parse_args()
    fisher_toolkit = not args.no_fisher_toolkit

    if args.dataset == 'pascal_voc':
        args.imdb_name = 'voc_2007_trainval'
        args.imdbval_name = 'voc_2007_test'
        args.set_cfgs = ['ANCHOR_SCALES', '[8, 16, 32]',
                         'ANCHOR_RATIOS', '[0.5,1,2]',
                         'MAX_NUM_GT_BOXES', '20']
    elif args.dataset == 'pascal_voc_0712':
        args.imdb_name = 'voc_2007_trainval+voc_2012_trainval'
        args.imdbval_name = 'voc_2007_test'
        args.set_cfgs = ['ANCHOR_SCALES', '[8, 16, 32]',
                         'ANCHOR_RATIOS', '[0.5,1,2]',
                         'MAX_NUM_GT_BOXES', '20']
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    if args.large_scale:
        args.cfg_file = 'cfgs/{}_ls.yml'.format(args.net)
    else:
        args.cfg_file = 'cfgs/{}.yml'.format(args.net)

    if args.cfg_file:
        cfg_from_file(args.cfg_file)
    if args.set_cfgs:
        cfg_from_list(args.set_cfgs)

    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    run_lth = args.num_rounds > 1
    if run_lth:
        if args.keep_percentage == 1.0:
            raise Exception('Pruning enabled (--nr > 1) but --kp is 1.0: nothing to prune.')
        if args.module_list == '0000000':
            raise Exception('Pruning enabled but --ml is all zeros: no modules selected.')
    else:
        if args.keep_percentage != 1.0:
            raise Exception('--nr 1 means no pruning but --kp != 1.0. Use --nr 2.')

    if fisher_toolkit:
        fisher_mode_str = "toolkit last-epoch accumulation"
    else:
        fisher_mode_str = f"post-hoc calibration ({args.fisher_batches} batches, cls_only={args.fisher_cls_only})"
        
    print(f"[Fisher v2] Fisher estimation mode: {fisher_mode_str}")

    cfg.TRAIN.USE_FLIPPED = True
    cfg.USE_GPU_NMS       = args.cuda
    imdb, roidb, ratio_list, ratio_index = combined_roidb(args.imdb_name)
    train_size = len(roidb)
    print(f'{train_size} roidb entries')

    output_dir = (
        f"{args.save_dir}/{args.net}/{args.dataset}"
        f"_bs{args.batch_size}"
        f"_lr{args.lr}"
        f"_lrds{args.lr_decay_step}"
        f"_kp{args.keep_percentage}"
        f"_nr{args.num_rounds}"
        f"_lri{args.late_reset_iter}"
        f"_lrw{args.lr_warmup}"
        f"_rs{args.random_seed}"
        f"_ml{args.module_list}_fisher"
    )
    if args.layerwise:
        output_dir += '_layerwise'
    if fisher_toolkit:
        output_dir += '_toolkit'

    checkpoint_step = int(train_size / args.batch_size) - 1

    final_ckpt = os.path.join(output_dir, f'faster_rcnn_{args.session}_{args.num_rounds}_{args.max_epochs}_{checkpoint_step}.pth')
    if os.path.exists(final_ckpt):
        print(f"Checkpoint exists: {final_ckpt} — skipping.")
        quit()

    os.makedirs(output_dir, exist_ok=True)

    sampler_batch = sampler(train_size, args.batch_size)
    dataset = roibatchLoader(roidb, ratio_list, ratio_index, args.batch_size, imdb.num_classes, training=True)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, sampler=sampler_batch, num_workers=args.num_workers)

    im_data = torch.FloatTensor(1)
    im_info = torch.FloatTensor(1)
    num_boxes = torch.LongTensor(1)
    gt_boxes = torch.FloatTensor(1)
    if args.cuda:
        im_data = im_data.cuda()
        im_info = im_info.cuda()
        num_boxes = num_boxes.cuda()
        gt_boxes = gt_boxes.cuda()
    im_data = Variable(im_data)
    im_info = Variable(im_info)
    num_boxes = Variable(num_boxes)
    gt_boxes = Variable(gt_boxes)

    if args.cuda:
        cfg.CUDA = True

    depth_map = {'res18': 18, 'res50': 50, 'res101': 101, 'res152': 152}
    fasterRCNN = resnet(imdb.classes, depth_map[args.net], pretrained=True, class_agnostic=args.class_agnostic)
    fasterRCNN.create_architecture()
    if args.cuda:
        fasterRCNN.cuda()
    if args.mGPUs:
        fasterRCNN = nn.DataParallel(fasterRCNN)

    if run_lth:
        fisher_pruner = FisherPruner(
            fasterRCNN,
            args.keep_percentage,
            args.num_rounds,
            args.late_reset_iter,
            args.module_list,
            class_weighted=args.class_weighted
        )
        n_total, n_prunable = 0, 0
        
        if args.mGPUs:
            inner = fasterRCNN.module
        else:
            inner = fasterRCNN
            
        for name, param in inner.named_parameters():
            n_total   += param.numel()
            if fisher_pruner.check_modules(name):
                n_prunable += param.numel()
        print(f'Pruneable params: {n_prunable:,} / {n_total:,} ({n_prunable / n_total * 100:.1f}%)')

    if args.use_tfboard:
        from tensorboardX import SummaryWriter
        logger = SummaryWriter('logs_fisher_v2')

    start_round = 0
    if args.resume_dir and run_lth:
        start_round = 1
        print(f"\n[RESUME] Bypassing Round 0. Loading assets from: {args.resume_dir}")
        
        init_ckpt_path = os.path.join(args.resume_dir, f'faster_rcnn_init_checkpoint_{args.late_reset_iter}.pth')
        dense_ckpt_path = os.path.join(args.resume_dir, f'faster_rcnn_{args.session}_1_{args.max_epochs}_{checkpoint_step}.pth')

        dense_ckpt = torch.load(dense_ckpt_path)
        if 'lth_pruner' in dense_ckpt and dense_ckpt['lth_pruner'] is not None:
            loaded_pruner = dense_ckpt['lth_pruner']
            fisher_pruner.set_fisher_scores(loaded_pruner._fisher_scores)
            print("[RESUME] Successfully loaded Fisher Scores from Dense Checkpoint.")
        else:
            raise Exception("Dense checkpoint does not contain 'lth_pruner' with Fisher scores!")

    ts = time.time()

    for cur_round in range(start_round, args.num_rounds):
        t_round_start = time.time()
        lr = args.lr

        params = []
        for key, value in dict(fasterRCNN.named_parameters()).items():
            if value.requires_grad:
                if 'bias' in key:
                    params += [{'params': [value], 'lr': lr * (cfg.TRAIN.DOUBLE_BIAS + 1), 'weight_decay': (cfg.TRAIN.BIAS_DECAY and cfg.TRAIN.WEIGHT_DECAY or 0)}]
                else:
                    params += [{'params': [value], 'lr': lr, 'weight_decay': cfg.TRAIN.WEIGHT_DECAY}]

        if args.optimizer == 'adam' and cur_round == 0:
            lr *= 0.1
            optimizer = torch.optim.Adam(params)
        else:
            optimizer = torch.optim.SGD(params, momentum=cfg.TRAIN.MOMENTUM)

        iters_per_epoch = int(train_size / args.batch_size)

        if cur_round >= 1:
            if start_round == 1 and cur_round == 1:
                 init_ckpt = torch.load(init_ckpt_path)
                 fisher_pruner.init_state_dict = init_ckpt['model']
                 if args.mGPUs:
                     fisher_pruner.init_state_dict = {'module.' + k: v for k, v in init_ckpt['model'].items()}
                 fisher_pruner.init_opt_state_dict = init_ckpt['optimizer']
            else:
                if args.resume_dir:
                    init_ckpt_path = os.path.join(args.resume_dir, f'faster_rcnn_init_checkpoint_{args.late_reset_iter}.pth')
                else:
                    init_ckpt_path = os.path.join(output_dir, f'faster_rcnn_init_checkpoint_{args.late_reset_iter}.pth')

                if (getattr(fisher_pruner, 'init_state_dict', None) is None or getattr(fisher_pruner, 'init_opt_state_dict', None) is None):
                    init_ckpt = torch.load(init_ckpt_path)
                    if args.mGPUs:
                        fisher_pruner.init_state_dict = {'module.' + k: v for k, v in init_ckpt['model'].items()}
                    else:
                        fisher_pruner.init_state_dict = init_ckpt['model']
                    fisher_pruner.init_opt_state_dict = init_ckpt['optimizer']

            fasterRCNN = fisher_pruner.generate_new_mask(fasterRCNN, cur_round)

            if fisher_toolkit and fisher_pruner._fisher_scores:
                print(f"\n[Round {cur_round + 1}] Using Fisher Stabilization Toolkit scores (accumulated during last epoch of Round 0).")
            else:
                print(f"\n[Round {cur_round + 1}] Fisher Stabilization Toolkit not available — running post-hoc calibration ({args.fisher_batches} batches, cls_only={args.fisher_cls_only})...")
                fisher_scores = fisher_pruner.compute_fisher_scores(model=fasterRCNN, dataloader=dataloader, n_batches=args.fisher_batches, cuda=args.cuda, cls_only=args.fisher_cls_only)
                fisher_pruner.set_fisher_scores(fisher_scores)
            if args.layerwise:
                fasterRCNN = fisher_pruner.generate_new_mask_layerwise(fasterRCNN, cur_round)
            else:
                fasterRCNN = fisher_pruner.generate_new_mask(fasterRCNN, cur_round)

            fasterRCNN.load_state_dict(fisher_pruner.init_state_dict)
            optimizer.load_state_dict(fisher_pruner.init_opt_state_dict)
            fisher_pruner.apply_mask_inplace(fasterRCNN)
            print(f"[Round {cur_round + 1}] Rewound to iter {args.late_reset_iter}, mask re-applied.")

        for epoch in range(args.start_epoch, args.max_epochs + 1):
            fasterRCNN.train()
            loss_temp = 0
            t_epoch = time.time()

            if epoch % (args.lr_decay_step + 1) == 0:
                adjust_learning_rate(optimizer, args.lr_decay_gamma)
                lr *= args.lr_decay_gamma

            if (run_lth and fisher_toolkit and epoch == args.max_epochs):
                print(f"\n[Round 1] Starting Fisher Stabilization Toolkit accumulation (epoch {epoch} of {args.max_epochs}, ~{iters_per_epoch} batches)...")
                fisher_pruner.start_fisher_accum(fasterRCNN)

            data_iter = iter(dataloader)

            for step in range(iters_per_epoch):
                iter_number = iters_per_epoch * (epoch - 1) + step

                if args.lr_warmup > iter_number and epoch == args.start_epoch:
                    if iter_number > 0:
                        mult = (iter_number + 1) / iter_number
                    else:
                        mult = 1 / args.lr_warmup
                    warmup_learning_rate(optimizer, mult)

                if (cur_round == 0 and run_lth and iter_number == fisher_pruner.late_reset_iter):
                    save_name = os.path.join(output_dir, f'faster_rcnn_init_checkpoint_{args.late_reset_iter}.pth')
                    save_ckpt = {
                        'session': args.session,
                        'epoch': epoch + 1,
                        'model': (fasterRCNN.module.state_dict() if args.mGPUs else fasterRCNN.state_dict()),
                        'optimizer': optimizer.state_dict(),
                        'pooling_mode': cfg.POOLING_MODE,
                        'class_agnostic': args.class_agnostic,
                    }
                    fisher_pruner.init_state_dict = fasterRCNN.state_dict()
                    fisher_pruner.init_opt_state_dict = optimizer.state_dict()
                    save_checkpoint(save_ckpt, save_name)
                    print(f'Saved init checkpoint: {save_name}')

                data = next(data_iter)
                with torch.no_grad():
                    im_data.resize_(data[0].size()).copy_(data[0])
                    im_info.resize_(data[1].size()).copy_(data[1])
                    gt_boxes.resize_(data[2].size()).copy_(data[2])
                    num_boxes.resize_(data[3].size()).copy_(data[3])

                fasterRCNN.zero_grad()
                rois, cls_prob, bbox_pred, rpn_loss_cls, rpn_loss_box, RCNN_loss_cls, RCNN_loss_bbox, rois_label = fasterRCNN(im_data, im_info, gt_boxes, num_boxes)

                loss = (rpn_loss_cls.mean() + rpn_loss_box.mean() + RCNN_loss_cls.mean() + RCNN_loss_bbox.mean())
                loss_temp += loss.item()

                optimizer.zero_grad()
                loss.backward()
                
                if (run_lth and fisher_toolkit and epoch == args.max_epochs):
                    gt_boxes_np = gt_boxes[0, :num_boxes[0]].cpu().numpy()
                    gt_classes = gt_boxes_np[:, 4]
                    fisher_pruner.step_fisher_accum(fasterRCNN, class_labels=gt_classes)

                if run_lth and cur_round >= 1:
                    clip_grad_norm_(fasterRCNN.parameters(), max_norm=10.0)

                optimizer.step()

                if run_lth and cur_round >= 1:
                    fisher_pruner.apply_mask_inplace(fasterRCNN)

                if step % args.disp_interval == 0:
                    t_now = time.time()
                    if step > 0:
                        loss_temp /= (args.disp_interval + 1)
                    if args.mGPUs:
                        l_rpn_cls = rpn_loss_cls.mean().item()
                        l_rpn_box = rpn_loss_box.mean().item()
                        l_rcnn_cls = RCNN_loss_cls.mean().item()
                        l_rcnn_box = RCNN_loss_bbox.mean().item()
                    else:
                        l_rpn_cls = rpn_loss_cls.item()
                        l_rpn_box = rpn_loss_box.item()
                        l_rcnn_cls = RCNN_loss_cls.item()
                        l_rcnn_box = RCNN_loss_bbox.item()

                    fg_cnt = torch.sum(rois_label.data.ne(0))
                    bg_cnt = rois_label.data.numel() - fg_cnt

                    round_tag = cur_round + 1
                    
                    toolkit_tag = ""
                    if run_lth and fisher_toolkit:
                        toolkit_tag = " [Fisher Stabilization Toolkit]"

                    print(f"[Fisher Stabilization Toolkit][round {round_tag}][s{args.session}][ep {epoch:2d}][it {step:4d}/{iters_per_epoch}]{toolkit_tag} loss: {loss_temp:.4f}  lr: {lr:.2e}")
                    print(f"\t\tfg/bg=({fg_cnt}/{bg_cnt}) rpn_cls:{l_rpn_cls:.4f} rpn_box:{l_rpn_box:.4f} rcnn_cls:{l_rcnn_cls:.4f} rcnn_box:{l_rcnn_box:.4f}")

                    if args.use_tfboard:
                        logger.add_scalars(
                            f'fisher_v2_s{args.session}/losses',
                            {'loss': loss_temp,
                             'rpn_cls': l_rpn_cls, 'rpn_box': l_rpn_box,
                             'rcnn_cls': l_rcnn_cls, 'rcnn_box': l_rcnn_box},
                            (epoch - 1) * iters_per_epoch + step
                        )
                    loss_temp = 0

            if (run_lth and fisher_toolkit and epoch == args.max_epochs):
                print(f"\n[Round 1] Last epoch done — finalising Fisher scores...")
                fisher_pruner.finalize_fisher_accum()
                print("[Round 1] Fisher scores ready. Round 2 pruning will use these instead of post-hoc calibration.")

            if epoch == args.max_epochs:
                save_name = os.path.join(output_dir, f'faster_rcnn_{args.session}_{cur_round+1}_{epoch}_{step}.pth')
                inner = fasterRCNN.module if args.mGPUs else fasterRCNN
                if run_lth and cur_round >= 1:
                    fisher_pruner.apply_mask_inplace(fasterRCNN)
                save_checkpoint({
                    'session': args.session,
                    'epoch': epoch + 1,
                    'model': inner.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'pooling_mode': cfg.POOLING_MODE,
                    'class_agnostic': args.class_agnostic,
                    'lth_pruner': fisher_pruner if run_lth else None,
                }, save_name)
                print(f'Saved: {save_name}')

            print(f'Epoch {epoch} time: {time.time() - t_epoch:.1f}s')

        t_round = time.time() - t_round_start
        if run_lth:
            print(fisher_pruner.get_lth_stats())
        print(f'Round {cur_round + 1} done in {t_round // 60:.0f}m {t_round % 60:.0f}s')

    print(f'Total time: {time.time() - ts:.1f}s')

    if args.use_tfboard:
        logger.close()
