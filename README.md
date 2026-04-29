# INF-117 Dental Segmentation Project

This repository contains the Mask R-CNN implementation for segmenting dental endodontic structures (roots, canals, lesions, etc.) in periapical X-rays.

## Project Structure
- `Train.py`: Main training script (configured for A100 GPU 1).
- `validate.py`: Evaluation on the validation set.
- `Test.py`: Final evaluation on the held-out test set.
- `Predict.py`: Inference on new images.
- `Check env.py`: Environment verification script.
- `convert_to_coco.py`: Dataset conversion and splitting utility.
- `monitor.sh`: Server monitoring script.

---

## Server Setup Guide (Step-by-Step)

### 1. Connect to the Server
Use your SSH config to connect:
```bash
ssh <your_alias_from_ssh_config>
```

### 2. Install Miniconda (Isolated)
If Conda is not installed, install it in your home directory:
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p ~/miniconda3
rm ~/miniconda.sh
eval "$(/home/$USER/miniconda3/bin/conda shell.bash hook)"
conda init
```

### 3. Create Environment
```bash
conda create -n inf117_dental python=3.11 -y
conda activate inf117_dental
```

### 4. Install Dependencies
Install PyTorch for CUDA 12.1 (standard for A100):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install ninja
pip install pyyaml fvcore iopath
pip install "setuptools<70"
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

### 5. Verify Setup
Run the environment check script to ensure GPU 1 is locked and dependencies are correct:
```bash
CUDA_VISIBLE_DEVICES=1 python "Check env.py"
```

---

## Training Workflow

### 1. Data Preparation
Ensure your images and labels are in the root folders, then run:
```bash
python convert_to_coco.py
```
This creates the `dataset/` folder with COCO JSON annotations and the 60/20/20 split.

### 2. Run Training
Start training in the background using `nohup` to prevent interruption:
```bash
CUDA_VISIBLE_DEVICES=1 nohup python Train.py > logs/train.log 2>&1 &
```
*Note: The PID will be printed. You can now safely close your terminal.*

### 3. Monitor Progress
Use the utility script or check logs:
```bash
bash monitor.sh
tail -f logs/train.log
```

---

## Evaluation & Inference

### Validation
Check metrics on the validation set:
```bash
CUDA_VISIBLE_DEVICES=1 python validate.py
```

### Testing (Run only ONCE)
Final evaluation on the test set:
```bash
CUDA_VISIBLE_DEVICES=1 python Test.py
```

### Prediction
Run inference on a specific image:
```bash
CUDA_VISIBLE_DEVICES=1 python Predict.py --input path/to/image.jpeg
```

---

## Safety & Resource Management
- **GPU Lock**: All scripts are hardcoded with `os.environ["CUDA_VISIBLE_DEVICES"] = "1"`. Do not change this unless authorized to use GPU 0.
- **Background Jobs**: Always use `nohup` for long training sessions.
- **Disk Usage**: Monitor your `output/` and `dataset/` folders to avoid filling shared storage.
