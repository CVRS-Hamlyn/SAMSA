# Advanced-SAM

## Install
python=3.12
HTC
```bash
pip install -r dependencies/requirements-dev.txt
sudo apt install build-essential
sudo apt-get install python3-dev
pip install --no-build-isolation -e .
```
SAM2
```bash
pip install -e ".[notebooks]"
```
```bash
pip install -e .
```
Install this pacakge requirements:
```bash
pip install -r requirements.txt
```

## Run

```bash
# Frozen models
python main.py --config configs/sam/hib.yaml
python main.py --config configs/pcc/hib.yaml
python main.py --config configs/equalized_sam/hib.yaml
python main.py --config configs/equalized_pcc/hib.yaml
python main.py --config configs/sam2/hib.yaml


models=(
    "finetune_sam2.1_tiny"
    "finetune_sam2.1_large"
    "finetune_sam2.1_tiny_prompted"
    "finetune_sam2.1_large_prompted"
)

# SAM2
python main.py --config configs/finetune_sam2.1_small/hib.yaml
python main.py --config configs/finetune_sam2.1_small/heipor.yaml
python main.py --config configs/finetune_sam2.1_small/slimbrain_ximea.yaml
python main.py --config configs/finetune_sam2.1_small/slimbrain_headwall.yaml

# SAMSA2
python main.py --config configs/finetune_sam2.1_small_prompted/hib.yaml
python main.py --config configs/finetune_sam2.1_small_prompted/heipor.yaml
python main.py --config configs/finetune_sam2.1_small_prompted/slimbrain_ximea.yaml
python main.py --config configs/finetune_sam2.1_small_prompted/slimbrain_headwall.yaml


#  Mix Train SAM and SAMSA2
models=(
    "finetune_sam2.1_tiny"
    "finetune_sam2.1_large"
    "finetune_sam2.1_tiny_prompted"
    "finetune_sam2.1_large_prompted"
)
# Loop through each model and run the Python script
for model in "${models[@]}"; do
    echo "====================================="
    echo "Running model: $model"
    echo "====================================="
    python mix_train.py --model-name "$model"
    sleep 10m
done
```