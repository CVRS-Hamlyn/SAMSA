# SAMSA

## Install

```bash
python == 3.11
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
# Clone [sam2](https://github.com/facebookresearch/sam2)
pip install -e <path/to/segment anything>
pip install -r requirements.txt
```

## Run
```bash
# frozen individual models
python main.py --config configs/sam/hib.yaml
python main.py --config configs/pcc/hib.yaml
python main.py --config configs/equalized_sam/hib.yaml
python main.py --config configs/equalized_pcc/hib.yaml
python main.py --config configs/sam2/hib.yaml
python main.py --config configs/cosine_sim/hib.yaml
python main.py --config configs/threshold_sam/hib.yaml

# SAM2 + hib dataset
python main.py --config configs/finetune_sam2/hib.yaml
# SAMSA + hib dataset
python main.py --config configs/finetune_sam2_hi_res/hib.yaml
```

## Extra
There's lot of extra code in here. The main branch is cleaner.