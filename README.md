# Pneumonia Detection from Chest X-ray (PyTorch)

A GPU-accelerated deep learning pipeline to classify chest X-ray images as Normal vs. Pneumonia. This project trains and evaluates a custom CNN in PyTorch on the widely used chest_xray dataset structure (train/val/test), with a clean, reproducible workflow and saved best-checkpointing by validation loss.

## Highlights

- Binary image classification: Normal vs. Pneumonia
- End-to-end PyTorch training loop with GPU support
- Deterministic data pipelines via torchvision
- Best checkpoint saving on validation loss
- Evaluation on held-out test split with loss reporting
- Lightweight, readable code structure for fast iteration

***

## Tech Stack

- Core
  - Python 3.x
  - PyTorch (torch, torchvision)
  - CUDA (optional; auto-detected)
- Data
  - torchvision.datasets.ImageFolder
  - torchvision.transforms (Resize, CenterCrop, Normalize)
- Training & Evaluation
  - torch.nn, torch.optim
  - CrossEntropyLoss, SGD optimizer
- Visualization & Notebook
  - Matplotlib
  - Jupyter/Colab
- Utilities
  - NumPy
  - gc (memory hygiene)
  - pytorch-lightning (installed; optional for future refactors)

***

## Project Structure

- Dataset layout (expected):
  - chest_xray/
    - train/
      - NORMAL/
      - PNEUMONIA/
    - val/
      - NORMAL/
      - PNEUMONIA/
    - test/
      - NORMAL/
      - PNEUMONIA/

- Notebook: pneumonia-checkpoint.ipynb
- Model checkpoint: model_tuber.pt (best val-loss)

***

## Data Pipeline

- Input directories: /content/drive/My Drive/chest_xray/{train,val,test}
- Preprocessing:
  - Resize(224, 224)
  - CenterCrop(224)
  - ToTensor()
  - Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

- Loading:
  - torchvision.datasets.ImageFolder for train/val/test
  - torch.utils.data.DataLoader with batch_size=32, shuffle=True

***

## Training Workflow

- Loss: CrossEntropyLoss
- Optimizer: SGD(lr=0.01)
- Epochs: 30 (modifiable)
- Loop:
  - Train step: forward → loss → backward → step
  - Validation step: forward only; accumulate val loss
  - Checkpoint: save best model when validation loss improves
- Early model selection:
  - After each epoch, if current_val_loss < best_val_loss:
    - Save model_tuber.pt
    - Update best_val_loss
  - Load best checkpoint at loop end for testing

***

## Evaluation

- Test loop on held-out test set
- Reports:
  - Aggregate Test Loss
- Utilities:
  - Batch-level prediction with torch.max
  - Optional per-class tallies scaffolded in code

***

## Results Snapshot

- Validation loss monitored per epoch
- Best checkpoint saved upon improvements
- Example test output:
  - Test Loss: ~0.61 (from provided run; varies with data/seed)


## Acknowledgements

- PyTorch team for the deep learning framework
- Dataset curators and community resources making chest X-ray research accessible

***

