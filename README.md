# Fisher Stabilization & KL Pruning for Faster R-CNN
This repository contains the evaluation framework for Fisher-information-based pruning and KL-guided optimization on Faster R-CNN (PASCAL VOC).

## Quick Start (Environment Setup)
Because vendor code (`lib/`) is not tracked in version control, you **must** apply the project patches after building the environment and before launching it.

### 1. Start Docker Environment
Please follow the [startup guide](startup/STARTUP_GUIDE.md).

### 2. Apply Local Patches
Inject core model modifications into the untracked model directory:
```bash
python setup/apply_patches.py
```

## Repository Structure
- `setup/` — Dynamic patching engine for tracking edits to unversioned library files.
- `prune_voc/` — Self-contained core code (Fisher pruner, KL fine-tuning, and data utilities).
- `CHANGES.md` — Detailed log of all added files and structural modifications.
