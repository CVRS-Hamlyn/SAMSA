# SAMSA2.0 and SAMSA

<p align="center">
  <a href="https://papers.miccai.org/miccai-2025/0804-Paper1453.html">📄 MICCAI 2025</a> |
  <a href="https://arxiv.org/abs/2508.00493v1">🖨️ SAMSA2.O (arXiv)</a>
</p>

This repository contains the official implementation for SAMSA and SAMSA2.0. 

## Installation

```
git clone --recursive https://github.com/CVRS-Hamlyn/SAMSA

pip install uv
uv pip install -r requirements.txt
```

## Simple Example

```python
from models import SAM, EqualizedSAM, SAM2, SAMSA, SAMSA2

```

## GUI

```bash
python gui.py
```

## Training and Evaluation

Training and evaluation script is available upon request, please raise an issue.


## Cite

```bibtex
@InProceedings{RodAlf_SAMSA_MICCAI2025,
        author = { Roddan, Alfie AND Czempiel, Tobias AND Xu, Chi AND Elson, Daniel S. AND Giannarou, Stamatia},
        title = { { SAMSA: Segment Anything Model enhanced with Spectral Angles for Hyperspectral Interactive Medical Image Segmentation } },
        booktitle = {proceedings of Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025},
        year = {2025},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 15968},
        month = {September},
        page = {478 -- 488}
}

@misc{roddan2025samsa20promptingsegment,
      title={SAMSA 2.0: Prompting Segment Anything with Spectral Angles for Hyperspectral Interactive Medical Image Segmentation}, 
      author={Alfie Roddan and Tobias Czempiel and Chi Xu and Daniel S. Elson and Stamatia Giannarou},
      year={2025},
      eprint={2508.00493},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2508.00493}, 
}
```