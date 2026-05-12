# --------------------------------------------------------
# Pytorch multi-GPU Faster R-CNN
# Licensed under The MIT License [see LICENSE for details]
# Written by Jiasen Lu, Jianwei Yang, based on code from Ross Girshick
# --------------------------------------------------------
"""
Group 7 
FISHER + Kullback Leibler MASK code 
Changes in lth.py + faster_Rcnn.py 
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import _init_paths
import os
import sys
import numpy as np
import argparse
import pprint
import pdb
import time
import collections
import hashlib
import json
import warnings
warnings.filterwarnings("ignore")

import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import copy

import torchvision.transforms as transforms
from torch.utils.data.sampler import Sampler

from roi_data_layer.roidb import combined_roidb
from roi_data_layer.roibatchLoader import roibatchLoader
from model.utils.config import cfg, cfg_from_file, cfg_from_list, get_output_dir
from model.utils.net_utils import weights_normal_init, save_net, load_net, \
      adjust_learning_rate, warmup_learning_rate, save_checkpoint, clip_gradient

from model.faster_rcnn.resnet import resnet
from model.faster_rcnn.lth import lth

def parse_args():
  """
  Parse input arguments
  """
  parser = argparse.ArgumentParser(description='Train a Fast R-CNN network')
  parser.add_argument('--dataset', dest='dataset',
                      help='training dataset',
                      default='pascal_voc', type=str)
  parser.add_argument('--net', dest='net',
                    help='res18, res50, res101',
                    default='res18', type=str)
  parser.add_argument('--start_epoch', dest='start_epoch',
                      help='starting epoch',
                      default=1, type=int)
  parser.add_argument('--epochs', dest='max_epochs',
                      help='number of epochs to train',
                      default=20, type=int)
  parser.add_argument('--disp_interval', dest='disp_interval',
                      help='number of iterations to display',
                      default=100, type=int)
  parser.add_argument('--checkpoint_interval', dest='checkpoint_interval',
                      help='number of iterations to display',
                      default=10000, type=int)

  parser.add_argument('--save_dir', dest='save_dir',
                      help='directory to save models', default="models",
                      type=str)
  parser.add_argument('--nw', dest='num_workers',
                      help='number of worker to load data',
                      default=0, type=int)
  parser.add_argument('--cuda', dest='cuda',
                      help='whether use CUDA',
                      action='store_true')
  parser.add_argument('--ls', dest='large_scale',
                      help='whether use large imag scale',
                      action='store_true')                      
  parser.add_argument('--mGPUs', dest='mGPUs',
                      help='whether use multiple GPUs',
                      action='store_true')
  parser.add_argument('--bs', dest='batch_size',
                      help='batch_size',
                      default=1, type=int)
  parser.add_argument('--cag', dest='class_agnostic',
                      help='whether perform class_agnostic bbox regression',
                      action='store_true')
  parser.add_argument('--rs', dest='random_seed',
                      help='seed for random operations',
                      default=0, type=int)

# config optimization
  parser.add_argument('--o', dest='optimizer',
                      help='training optimizer',
                      default="sgd", type=str)
  parser.add_argument('--lr', dest='lr',
                      help='starting learning rate',
                      default=0.001, type=float)
  parser.add_argument('--lr_decay_step', dest='lr_decay_step',
                      help='step to do learning rate decay, unit is epoch',
                      default=5, type=int)
  parser.add_argument('--lr_decay_gamma', dest='lr_decay_gamma',
                      help='learning rate decay ratio',
                      default=0.1, type=float)
  parser.add_argument('--lr_warmup', dest='lr_warmup',
                      help='warmup period for learning rate',
                      default=0, type=int)

#lth
  parser.add_argument('--kp', dest='keep_percentage',
                      help='percentage of weights to keep (0-1)',
                      default=1.0, type=float)
  parser.add_argument('--nr', dest='num_rounds',
                      help='number of rounds for iterative pruning, 2 is for one shot pruning',
                      default=1, type=int)
  parser.add_argument('--lri', dest='late_reset_iter',
                      help='iteration number of initial model training to reset to',
                      default=0, type=int)
  parser.add_argument('--ml', dest='module_list',
                      help='7 character binary string for modules to prune (base_conv|top_conv|rpn_conv|top_fc|rpn_fc|downsample|bn). 1 means module is pruned',
                      default="0000000", type=str)
  parser.add_argument('--layerwise', dest='layerwise',
                      help='whether to use layerwise pruning',
                      action='store_true')

# set training session
  parser.add_argument('--s', dest='session',
                      help='training session',
                      default=1, type=int)

  parser.add_argument('--checksession', dest='checksession',
                      help='checksession to load model',
                      default=1, type=int)
  parser.add_argument('--checkepoch', dest='checkepoch',
                      help='checkepoch to load model',
                      default=1, type=int)
  parser.add_argument('--checkpoint', dest='checkpoint',
                      help='checkpoint to load model',
                      default=0, type=int)
# log and display
  parser.add_argument('--use_tfb', dest='use_tfboard',
                      help='whether use tensorboard',
                      action='store_true')

  args = parser.parse_args()
  return args


class sampler(Sampler):
  def __init__(self, train_size, batch_size):
    self.num_data = train_size
    self.num_per_batch = int(train_size / batch_size)
    self.batch_size = batch_size
    self.range = torch.arange(0,batch_size).view(1, batch_size).long()
    self.leftover_flag = False
    if train_size % batch_size:
      self.leftover = torch.arange(self.num_per_batch*batch_size, train_size).long()
      self.leftover_flag = True

  def __iter__(self):
    rand_num = torch.randperm(self.num_per_batch).view(-1,1) * self.batch_size
    self.rand_num = rand_num.expand(self.num_per_batch, self.batch_size) + self.range

    self.rand_num_view = self.rand_num.view(-1)

    if self.leftover_flag:
      self.rand_num_view = torch.cat((self.rand_num_view, self.leftover),0)

    return iter(self.rand_num_view)

  def __len__(self):
    return self.num_data


def estimate_detection_fisher(fasterRCNN, dataloader, lth_pruner, num_batches,
                              im_data, im_info, gt_boxes, num_boxes):

    fasterRCNN.train()
    lth_pruner.reset_fisher()

    used_batches = 0
    data_iter = iter(dataloader)

    for _ in range(num_batches):
        try:
            data = next(data_iter)
        except StopIteration:
            break

        with torch.no_grad():
            im_data.resize_(data[0].size()).copy_(data[0])
            im_info.resize_(data[1].size()).copy_(data[1])
            gt_boxes.resize_(data[2].size()).copy_(data[2])
            num_boxes.resize_(data[3].size()).copy_(data[3])

        fasterRCNN.zero_grad()

        rois, cls_prob, bbox_pred, \
        rpn_loss_cls, rpn_loss_box, \
        RCNN_loss_cls, RCNN_loss_bbox, \
        rois_label, rpn_cls_score, rpn_bbox_pred = fasterRCNN(im_data, im_info, gt_boxes, num_boxes)

        det_loss = (
            rpn_loss_cls.mean()
            + rpn_loss_box.mean()
            + RCNN_loss_cls.mean()
            + RCNN_loss_bbox.mean()
        )

        det_loss.backward()
        lth_pruner.update_fisher_from_grads(fasterRCNN)

        used_batches += 1

    lth_pruner.normalize_fisher(used_batches)


def estimate_kl_mask_score(fasterRCNN, teacher_model, dataloader, lth_pruner,
                           num_batches, im_data, im_info, gt_boxes, num_boxes):

    fasterRCNN.train()
    teacher_model.eval()
    

    for p in fasterRCNN.parameters():
        p.requires_grad = True
    
    for p in teacher_model.parameters():
        p.requires_grad = False

    lth_pruner.reset_kl_score()
    used_batches = 0
    data_iter = iter(dataloader)

    for _ in range(num_batches):
        try:
            data = next(data_iter)
        except StopIteration:
            break

        with torch.no_grad():
            im_data.resize_(data[0].size()).copy_(data[0])
            im_info.resize_(data[1].size()).copy_(data[1])
            gt_boxes.resize_(data[2].size()).copy_(data[2])
            num_boxes.resize_(data[3].size()).copy_(data[3])

        fasterRCNN.zero_grad(set_to_none=True)
        teacher_model.zero_grad(set_to_none=True)

        with torch.no_grad():
            teacher_rois, _, _, _, _, _, _, _, _, _ = teacher_model(
                im_data, im_info, gt_boxes, num_boxes
            )
        
            teacher_logits_aligned, _ = teacher_model.forward_with_rois(
                im_data, im_info, gt_boxes, num_boxes, teacher_rois
            )
            
        student_logits_aligned, _ = fasterRCNN.forward_with_rois(
            im_data, im_info, gt_boxes, num_boxes, teacher_rois
        )
        
        # temperature based logits softmax
        kl_loss = distill_kl_logits(
            student_logits_aligned,
            teacher_logits_aligned.detach(),
            T=4.0
        )
        print("student logits requires_grad:", student_logits_aligned.requires_grad)
        print("student logits grad_fn:", student_logits_aligned.grad_fn)
        
        student_logits_aligned.retain_grad()
                

        kl_loss.backward()

        if used_batches == 0:
            print("KL loss:", kl_loss.item())
            print("logit diff:", (student_logits_aligned - teacher_logits_aligned).abs().mean().item())
        
            nonzero = 0
            for name, param in fasterRCNN.named_parameters():
                if param.grad is not None and param.grad.abs().sum() > 0:
                    print("KL gradient reaches:", name, param.grad.abs().mean().item())
                    nonzero += 1
            print("Nonzero KL grad params:", nonzero)
        
        lth_pruner.update_kl_score_from_grads(fasterRCNN)

        used_batches += 1
        del teacher_rois
        del teacher_logits_aligned
        del student_logits_aligned
        del kl_loss
        torch.cuda.empty_cache()

    lth_pruner.normalize_kl_score(used_batches)

def distill_kl_logits(student_logits, teacher_logits, T=4.0):
    student_logits = student_logits.view(-1, student_logits.size(-1))
    teacher_logits = teacher_logits.view(-1, teacher_logits.size(-1))

    student_log_prob = F.log_softmax(student_logits / T, dim=1)
    teacher_prob = F.softmax(teacher_logits.detach() / T, dim=1)

    kl = F.kl_div(
        student_log_prob,
        teacher_prob,
        reduction="batchmean"
    )

    return kl * (T * T)

def make_provisional_fisher_student(fasterRCNN, lth_pruner, imdb, args,
                                    keep_percentage=0.2):
    """
    Create a temporary student model pruned by Fisher to make KL with teacher
    """

    # Build new model
    if args.net == 'res101':
        student = resnet(imdb.classes, 101, pretrained=False, class_agnostic=args.class_agnostic)
    elif args.net == 'res50':
        student = resnet(imdb.classes, 50, pretrained=False, class_agnostic=args.class_agnostic)
    elif args.net == 'res18':
        student = resnet(imdb.classes, 18, pretrained=False, class_agnostic=args.class_agnostic)
    elif args.net == 'res152':
        student = resnet(imdb.classes, 152, pretrained=False, class_agnostic=args.class_agnostic)
    else:
        raise ValueError("Unknown net")

    student.create_architecture()

    if args.mGPUs:
        student.load_state_dict(copy.deepcopy(fasterRCNN.module.state_dict()))
    else:
        student.load_state_dict(copy.deepcopy(fasterRCNN.state_dict()))

    if args.cuda:
        student.cuda()

    tmp_pruner = lth(
        student,
        keep_percentage,
        lth_pruner.n_rounds,
        lth_pruner.late_reset_iter,
        lth_pruner.module_list
    )
    
    # copy Fisher scores from main pruner
    for name in tmp_pruner.fisher:
        tmp_pruner.fisher[name] = lth_pruner.fisher[name].detach().clone()
    
    # disable KL for provisional mask
    tmp_pruner.alpha_kl = 0.0
    for name in tmp_pruner.kl_score:
        tmp_pruner.kl_score[name].zero_()

    # Since nr=2 and cur_round=1, this gives direct one-shot provisional keep
    student = tmp_pruner.generate_new_mask(student, pruning_round=1)
    student = tmp_pruner.apply_mask(student)

    return student, tmp_pruner

if __name__ == '__main__':

  args = parse_args()

  # print('Called with args:')
  # print(args)

  if args.dataset == "pascal_voc":
      args.imdb_name = "voc_2007_trainval"
      args.imdbval_name = "voc_2007_test"
      args.set_cfgs = ['ANCHOR_SCALES', '[8, 16, 32]', 'ANCHOR_RATIOS', '[0.5,1,2]', 'MAX_NUM_GT_BOXES', '20']
  elif args.dataset == "pascal_voc_0712":
      args.imdb_name = "voc_2007_trainval+voc_2012_trainval"
      args.imdbval_name = "voc_2007_test"
      args.set_cfgs = ['ANCHOR_SCALES', '[8, 16, 32]', 'ANCHOR_RATIOS', '[0.5,1,2]', 'MAX_NUM_GT_BOXES', '20']
  elif args.dataset == "coco":
      args.imdb_name = "coco_2014_train+coco_2014_valminusminival"
      args.imdbval_name = "coco_2014_minival"
      args.set_cfgs = ['ANCHOR_SCALES', '[4, 8, 16, 32]', 'ANCHOR_RATIOS', '[0.5,1,2]', 'MAX_NUM_GT_BOXES', '50']
  elif args.dataset == "imagenet":
      args.imdb_name = "imagenet_train"
      args.imdbval_name = "imagenet_val"
      args.set_cfgs = ['ANCHOR_SCALES', '[4, 8, 16, 32]', 'ANCHOR_RATIOS', '[0.5,1,2]', 'MAX_NUM_GT_BOXES', '30']
  elif args.dataset == "vg":
      # train sizes: train, smalltrain, minitrain
      # train scale: ['150-50-20', '150-50-50', '500-150-80', '750-250-150', '1750-700-450', '1600-400-20']
      args.imdb_name = "vg_150-50-50_minitrain"
      args.imdbval_name = "vg_150-50-50_minival"
      args.set_cfgs = ['ANCHOR_SCALES', '[4, 8, 16, 32]', 'ANCHOR_RATIOS', '[0.5,1,2]', 'MAX_NUM_GT_BOXES', '50']

  args.cfg_file = "cfgs/{}_ls.yml".format(args.net) if args.large_scale else "cfgs/{}.yml".format(args.net)

  if args.cfg_file is not None:
    cfg_from_file(args.cfg_file)
  if args.set_cfgs is not None:
    cfg_from_list(args.set_cfgs)

  # print('Using config:')
  # pprint.pprint(cfg)
  np.random.seed(args.random_seed)
  torch.manual_seed(args.random_seed)

  #torch.backends.cudnn.benchmark = True
  if torch.cuda.is_available() and not args.cuda:
    print("WARNING: You have a CUDA device, so you should probably run with --cuda")

  run_lth = args.num_rounds>1

  if run_lth:
    if args.keep_percentage == 1.0:
      raise Exception('LTH pruning enabled but keep percentage is 100%')
    if args.module_list == '0000000':
      raise Exception('LTH pruning enabled but no modules set to prune mode')
  else:
    if args.keep_percentage != 1.0:
      raise Exception('LTH pruning disabled but keep percentage not 100%')
    if args.module_list != '0000000':
      raise Exception('LTH pruning disabled but some module set to prune mode')

  # train set
  # -- Note: Use validation set and disable the flipped to enable faster loading.
  cfg.TRAIN.USE_FLIPPED = True
  cfg.USE_GPU_NMS = args.cuda
  imdb, roidb, ratio_list, ratio_index = combined_roidb(args.imdb_name)
  train_size = len(roidb)


    
  print('{:d} roidb entries'.format(len(roidb)))

  output_dir = args.save_dir + "/" + args.net + "/" + args.dataset
  output_dir += f"_bs{args.batch_size}_lr{args.lr}_lrds{args.lr_decay_step}_kp{args.keep_percentage}_"+\
                f"nr{args.num_rounds}_lri{args.late_reset_iter}_lrw{args.lr_warmup}_rs{args.random_seed}_ml{args.module_list}"
  output_dir += "_layerwise" if args.layerwise else ""
  checkpoint = int(len(roidb)/args.batch_size)-1

  output_dir_round1 = output_dir

  if os.path.exists(os.path.join(output_dir,f'faster_rcnn_{args.session}_{args.num_rounds}_{args.max_epochs}_{checkpoint}.pth')):
    quit()
  sampler_batch = sampler(train_size, args.batch_size)

  dataset = roibatchLoader(roidb, ratio_list, ratio_index, args.batch_size, \
                           imdb.num_classes, training=True)

  dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                            sampler=sampler_batch, num_workers=args.num_workers)

  # initilize the tensor holder here.
  im_data = torch.FloatTensor(1)
  im_info = torch.FloatTensor(1)
  num_boxes = torch.LongTensor(1)
  gt_boxes = torch.FloatTensor(1)

  # ship to cuda
  if args.cuda:
    im_data = im_data.cuda()
    im_info = im_info.cuda()
    num_boxes = num_boxes.cuda()
    gt_boxes = gt_boxes.cuda()

  # make variable
  im_data = Variable(im_data)
  im_info = Variable(im_info)
  num_boxes = Variable(num_boxes)
  gt_boxes = Variable(gt_boxes)

  if args.cuda:
    cfg.CUDA = True

  # initilize the network here.
  if args.net == 'res101':
    fasterRCNN = resnet(imdb.classes, 101, pretrained=True, class_agnostic=args.class_agnostic)
  elif args.net == 'res50':
    fasterRCNN = resnet(imdb.classes, 50, pretrained=True, class_agnostic=args.class_agnostic)
  elif args.net == 'res18':
    fasterRCNN = resnet(imdb.classes, 18, pretrained=True, class_agnostic=args.class_agnostic)
  elif args.net == 'res152':
    fasterRCNN = resnet(imdb.classes, 152, pretrained=True, class_agnostic=args.class_agnostic)
  else:
    print("network is not defined")
    pdb.set_trace()

  fasterRCNN.create_architecture()

  if args.cuda:
    fasterRCNN.cuda()

  if args.mGPUs:
    fasterRCNN = nn.DataParallel(fasterRCNN)

  if run_lth:
    lth_pruner = lth(fasterRCNN, args.keep_percentage, args.num_rounds, args.late_reset_iter, args.module_list)
    n_total = 0
    n_params = 0
    for name, param in fasterRCNN.named_parameters():
      n_total += param.numel()
      if lth_pruner.check_modules(name):
        n_params += param.numel()
    print(f'Param percentage for pruning: {n_params/n_total*100}%')

  ts = time.time()
  
  teacher_model = None 
    
  # load dense trained model before pruning
  #checkpoint_parent = torch.load("models/res50/pascal_voc_bs8_lr0.01_lrds10_kp0.2_nr2_lri600_lrw600_rs0_ml1111111/faster_rcnn_1_1_12_1251.pth")
  checkpoint_parent = torch.load("models/res18/base/faster_rcnn_1_1_12_834.pth")  
  fasterRCNN.load_state_dict(checkpoint_parent["model"])  
  #checkpoint_child = torch.load("models/res50/pascal_voc_bs8_lr0.01_lrds10_kp0.2_nr2_lri600_lrw600_rs0_ml1111111/faster_rcnn_init_checkpoint_600.pth")
  checkpoint_child = torch.load("models/res18/base/faster_rcnn_init_checkpoint_600.pth")
  lth_pruner.init_state_dict = checkpoint_child["model"]  
  lth_pruner.init_opt_state_dict = checkpoint_child["optimizer"]  

  # For training  
  #for cur_round in range(args.num_rounds):
  for cur_round in range(1, args.num_rounds):    
    start_round = time.time() 
    
    lr = cfg.TRAIN.LEARNING_RATE
    lr = args.lr
    #tr_momentum = cfg.TRAIN.MOMENTUM
    #tr_momentum = args.momentum

    if cur_round == 0:
      cur_output_dir = output_dir_round1
    else:
      cur_output_dir = output_dir

    if not os.path.exists(cur_output_dir):
      os.makedirs(cur_output_dir)
    params = []

    for key, value in dict(fasterRCNN.named_parameters()).items():
      if value.requires_grad:
        if 'bias' in key:
          params += [{'params':[value],'lr':lr*(cfg.TRAIN.DOUBLE_BIAS + 1), \
                  'weight_decay': cfg.TRAIN.BIAS_DECAY and cfg.TRAIN.WEIGHT_DECAY or 0}]
        else:
          params += [{'params':[value],'lr':lr, 'weight_decay': cfg.TRAIN.WEIGHT_DECAY}]

    if args.optimizer == "adam" and cur_round ==0:
      lr = lr * 0.1
      optimizer = torch.optim.Adam(params)

    elif args.optimizer == "sgd":
      optimizer = torch.optim.SGD(params, momentum=cfg.TRAIN.MOMENTUM)

    iters_per_epoch = int(train_size / args.batch_size)

    if args.use_tfboard:
      from tensorboardX import SummaryWriter
      logger = SummaryWriter("logs")


    if cur_round >= 1:
        if lth_pruner.init_state_dict is None or lth_pruner.init_opt_state_dict is None:
            init_checkpoint = torch.load(
                os.path.join(output_dir_round1, f'faster_rcnn_init_checkpoint_{args.late_reset_iter}.pth')
            )
    
            if args.mGPUs:
                lth_pruner.init_state_dict = {"module." + k: v for k, v in init_checkpoint["model"].items()}
            else:
                lth_pruner.init_state_dict = init_checkpoint["model"]
    
            lth_pruner.init_opt_state_dict = init_checkpoint["optimizer"]
    
        print("Creating dense teacher model...")
    
        #teacher_model = resnet(imdb.classes, 18, pretrained=False, class_agnostic=args.class_agnostic)
        if args.net == 'res101':
            teacher_model = resnet(imdb.classes, 101, pretrained=False, class_agnostic=args.class_agnostic)
        elif args.net == 'res50':
            teacher_model = resnet(imdb.classes, 50, pretrained=False, class_agnostic=args.class_agnostic)
        elif args.net == 'res18':
            teacher_model = resnet(imdb.classes, 18, pretrained=False, class_agnostic=args.class_agnostic)
        elif args.net == 'res152':
            teacher_model = resnet(imdb.classes, 152, pretrained=False, class_agnostic=args.class_agnostic)
            
        teacher_model.create_architecture()
    
        if args.mGPUs:
            teacher_model.load_state_dict(copy.deepcopy(fasterRCNN.module.state_dict()))
        else:
            teacher_model.load_state_dict(copy.deepcopy(fasterRCNN.state_dict()))
    
        if args.cuda:
            teacher_model.cuda()
    
        teacher_model.eval()
        for p in fasterRCNN.parameters():
            p.requires_grad = True
        for p in teacher_model.parameters():
            p.requires_grad = False
    
        print("Estimating detection Fisher score on dense parent...")
        estimate_detection_fisher(
            fasterRCNN=fasterRCNN,
            dataloader=dataloader,
            lth_pruner=lth_pruner,
            num_batches=200,
            im_data=im_data,
            im_info=im_info,
            gt_boxes=gt_boxes,
            num_boxes=num_boxes
        )
    
        print("Creating provisional Fisher-pruned student for KL scoring...")
        provisional_student, provisional_pruner = make_provisional_fisher_student(
            fasterRCNN=fasterRCNN,
            lth_pruner=lth_pruner,
            imdb=imdb,
            args=args,
            keep_percentage=0.2 # Teacher
        )
    
        print("Estimating reverse-KL mask score using provisional student vs dense teacher...")
        estimate_kl_mask_score(
            fasterRCNN=provisional_student,
            teacher_model=teacher_model,
            dataloader=dataloader,
            lth_pruner=provisional_pruner,
            num_batches=50,
            im_data=im_data,
            im_info=im_info,
            gt_boxes=gt_boxes,
            num_boxes=num_boxes
        )

        for name in lth_pruner.kl_score:
            lth_pruner.kl_score[name] = provisional_pruner.kl_score[name].detach().clone()
        
        lth_pruner.alpha_kl = 0.1
            
        total_kl = 0.0
        nonzero_kl = 0
        total_num = 0
        
        for name in lth_pruner.kl_score:
            k = lth_pruner.kl_score[name]
            total_kl += k.sum().item()
            nonzero_kl += torch.sum(k > 0).item()
            total_num += k.numel()
        
        print("KL score sum:", total_kl)
        print("KL score nonzero:", nonzero_kl, "/", total_num)


        
        print("Generating final Fisher + KL one-shot mask...")
        if args.layerwise:
            fasterRCNN = lth_pruner.generate_new_mask_layerwise(fasterRCNN, cur_round)
        else:
            fasterRCNN = lth_pruner.generate_new_mask(fasterRCNN, cur_round)
    
        print("Layer sparsity after final pruning:")
        for name in lth_pruner.mask:
            sparsity = 100.0 * torch.sum(lth_pruner.mask[name] == 0).item() / lth_pruner.mask[name].numel()
            print(name, "sparsity:", sparsity)
    
        print("Resetting student to late-reset checkpoint...")
        fasterRCNN.load_state_dict(lth_pruner.init_state_dict)
        optimizer.load_state_dict(lth_pruner.init_opt_state_dict)
    
        print("Applying final mask...")
        fasterRCNN = lth_pruner.apply_mask(fasterRCNN)
    
        del provisional_student
        del teacher_model
        torch.cuda.empty_cache()

      
    for epoch in range(args.start_epoch, args.max_epochs + 1):
      # setting to train mode
      fasterRCNN.train()
      loss_temp = 0
      start = time.time()
      es = time.time()

      if epoch % (args.lr_decay_step + 1) == 0:
          adjust_learning_rate(optimizer, args.lr_decay_gamma)
          lr *= args.lr_decay_gamma

      data_iter = iter(dataloader)
      for step in range(iters_per_epoch):
        iter_number = iters_per_epoch*(epoch-1)+step
        if args.lr_warmup > iter_number:
          if epoch==args.start_epoch:
            mult = (iter_number+1)/iter_number if iter_number > 0 else 1/args.lr_warmup
            warmup_learning_rate(optimizer, mult)
        if cur_round == 0 and run_lth and iter_number == lth_pruner.late_reset_iter:
          save_name = os.path.join(output_dir_round1, 'faster_rcnn_init_checkpoint_{}.pth'.format(args.late_reset_iter))
          save_ckpt_dict = {
              'session': args.session,
              'epoch': epoch + 1,
              'model': fasterRCNN.module.state_dict() if args.mGPUs else fasterRCNN.state_dict(),
              'optimizer': optimizer.state_dict(),
              'pooling_mode': cfg.POOLING_MODE,
              'class_agnostic': args.class_agnostic,
            }
          if run_lth:
            save_ckpt_dict['lth_pruner'] = lth_pruner
            lth_pruner.init_state_dict = fasterRCNN.state_dict()
            lth_pruner.init_opt_state_dict = optimizer.state_dict()

          save_checkpoint(save_ckpt_dict, save_name)
          print('save model: {}'.format(save_name))


        data = next(data_iter)
        with torch.no_grad():
                im_data.resize_(data[0].size()).copy_(data[0])
                im_info.resize_(data[1].size()).copy_(data[1])
                gt_boxes.resize_(data[2].size()).copy_(data[2])
                num_boxes.resize_(data[3].size()).copy_(data[3])

        fasterRCNN.zero_grad()
        rois, cls_prob, bbox_pred, \
        rpn_loss_cls, rpn_loss_box, \
        RCNN_loss_cls, RCNN_loss_bbox, \
        rois_label, rpn_cls_score, rpn_bbox_pred = fasterRCNN(im_data, im_info, gt_boxes, num_boxes)
        
        loss = (
    rpn_loss_cls.mean()
    + rpn_loss_box.mean()
    + RCNN_loss_cls.mean()
    + RCNN_loss_bbox.mean()
)
          
        loss_temp += loss.item()

        # backward
        optimizer.zero_grad()
        loss.backward()


        for name, param in fasterRCNN.named_parameters():
            if name in lth_pruner.mask and param.grad is not None:
                param.grad.data *= lth_pruner.mask[name]
          
        
        optimizer.step()

        if run_lth:
          fasterRCNN = lth_pruner.apply_mask(fasterRCNN)
          

        if step % args.disp_interval == 0:
          end = time.time()
          if step > 0:
            loss_temp /= (args.disp_interval + 1)

          if args.mGPUs:
            loss_rpn_cls = rpn_loss_cls.mean().item()
            loss_rpn_box = rpn_loss_box.mean().item()
            loss_rcnn_cls = RCNN_loss_cls.mean().item()
            loss_rcnn_box = RCNN_loss_bbox.mean().item()
            fg_cnt = torch.sum(rois_label.data.ne(0))
            bg_cnt = rois_label.data.numel() - fg_cnt
          else:
            loss_rpn_cls = rpn_loss_cls.item()
            loss_rpn_box = rpn_loss_box.item()
            loss_rcnn_cls = RCNN_loss_cls.item()
            loss_rcnn_box = RCNN_loss_bbox.item()
            fg_cnt = torch.sum(rois_label.data.ne(0))
            bg_cnt = rois_label.data.numel() - fg_cnt

          print("[round %d][session %d][epoch %2d][iter %4d/%4d] loss: %.4f, lr: %.2e" \
                  % (cur_round+1, args.session, epoch, step, iters_per_epoch, loss_temp, lr))
            
          print("\t\t\tfg/bg=(%d/%d), time cost: %f" % (fg_cnt, bg_cnt, end-start))
            
          print("\t\t\trpn_cls: %.4f, rpn_box: %.4f, rcnn_cls: %.4f, rcnn_box %.4f" \
                  % (loss_rpn_cls, loss_rpn_box, loss_rcnn_cls, loss_rcnn_box))  
          
            
          if args.use_tfboard:
            info = {
              'loss': loss_temp,
              'loss_rpn_cls': loss_rpn_cls,
              'loss_rpn_box': loss_rpn_box,
              'loss_rcnn_cls': loss_rcnn_cls,
              'loss_rcnn_box': loss_rcnn_box
            }
            logger.add_scalars("logs_s_{}/losses".format(args.session), info, (epoch - 1) * iters_per_epoch + step)

          loss_temp = 0
          start = time.time()
      ee = time.time()

      if epoch == args.max_epochs:
        save_name = os.path.join(cur_output_dir, 'faster_rcnn_{}_{}_{}_{}.pth'.format(args.session, cur_round+1, epoch, step))
        save_ckpt_dict = {
            'session': args.session,
            'epoch': epoch + 1,
            'model': fasterRCNN.module.state_dict() if args.mGPUs else fasterRCNN.state_dict(),
            'optimizer': optimizer.state_dict(),
            'pooling_mode': cfg.POOLING_MODE,
            'class_agnostic': args.class_agnostic,
          }
        if run_lth:
          save_ckpt_dict['lth_pruner'] = lth_pruner

        save_checkpoint(save_ckpt_dict, save_name)
        print('save model: {}'.format(save_name))
      print('time taken : {:.4f} s'.format(ee-es))

    time_elapsed = time.time() - start_round
    if run_lth:
      print_str = lth_pruner.get_lth_stats()+'\nRound {} training complete in {:.0f}m {:.0f}s'.format(cur_round+1,time_elapsed // 60, time_elapsed % 60)
      print(print_str)

  print('Total training time: {:.4f} s'.format(time.time()-ts))
  if args.use_tfboard:
    logger.close()
