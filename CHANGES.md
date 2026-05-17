# Changes

## New Infrastructure & Setup Environment
- **Dockerfile, docker-compose, .dockerignore** — Docker environment setup for the project.
- **[startup_docker.py](startup/startup_docker.py)** — Script for automatically starting and attaching to a Docker container.
- **[setup/](setup/)** — Environment patch orchestration suite. Contains code modifications targeting unversioned/vendor components of the core architecture.
  - **[apply_patches.py](setup/apply_patches.py)** — Recursive file-routing patch engine. Recreates paths, automatically takes non-destructive backups (`*.bak`), and injects custom modifications into the untracked model code.

## New Feature Components
All core mechanics developed for the project are self-contained here:
- **[fisher_pruner.py](prune_voc/fisher_pruner.py)** — Fisher-based pruner class with Fisher accumulation, class-weighted boosting, and anti-layer-collapse mask generation.
- **[trainval_net_fisher.py](prune_voc/trainval_net_fisher.py)** — Training script adapted for Fisher-based pruning.
- **[get_class_frequencies.py](prune_voc/get_class_frequencies.py)** — Script for computing per-class frequencies from the VOC dataset.
- **[fisher_kl_fine.py](prune_voc/fisher_kl_fine.py)** — Main finetuning script with teacher model setup, checkpoint loading, Fisher estimation, student model creation, and KL loss integration. Functions: `estimate_detection_fisher()`, `zero_model_gradients()`, `reverse_kl_gradients()`, `build_teacher_from_model()`, `inner_model()`, `load_checkpoint_into_model()`.
- **[lth_fine.py](prune_voc/lth_fine.py)** — Added Fisher buffer management and Fisher-based mask generation. New functions: `create_fisher_buffers()`, `reset_fisher()`, `update_fisher_from_grads()`, `normalize_fisher()`, `fisher_score()`, `generate_new_mask()`.
- **[faster_rcnn_fine.py](prune_voc/faster_rcnn_fine.py)** — Faster R-CNN extended with `forward_with_rois()` to support KL distillation using external region proposals.
- **[fisher_kl_maskpruning.py](prune_voc/fisher_kl_maskpruning__1_.py)** — Main mask pruning script; added teacher model setup, Fisher estimation, provisional student, reverse KL mask scoring, and mask application. Functions: `estimate_kl_mask_score()`, `distill_kl_logits()`, `make_provisional_fisher_student()`.


# Modified Files
The changes for these components are stored staging-ready in `setup/modified_files/` and automatically applied upon environment setup execution:
- **[lth.py](setup/modified_files/lib/model/faster_rcnn/lth.py)** — LTH pruner extended with KL score buffers and combined Fisher+KL mask generation. Functions: `create_kl_score_buffers()`, `reset_kl_score()`, `update_kl_score_from_grads()`, `normalize_kl_score()`.
- **[faster_rcnn.py](setup/modified_files/lib/model/faster_rcnn/faster_rcnn.py)** — Added `forward_with_rois()` for KL mask scoring using external proposals.

