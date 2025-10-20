# SAMSA2.0 and SAMSA

<p align="center">
  <a href="https://papers.miccai.org/miccai-2025/0804-Paper1453.html">📄 MICCAI 2025</a> |
  <a href="https://arxiv.org/abs/2508.00493v1">🖨️ SAMSA2.O (arXiv)</a>
</p>

SAMSA and SAMSA2.0 are advanced frameworks for **interactive medical image segmentation** using hyperspectral data. 
They enhance the Segment Anything Model (SAM) by integrating **spectral angles**, providing more accurate segmentation for complex medical images.


## Installation

```bash
git clone --recursive https://github.com/CVRS-Hamlyn/SAMSA
cd SAMSA
pip install -e "third_party/sam2/.[notebooks]"
pip install -r requirements.txt
```

## GUI

Hyperspectral images are quite large. Therefore to test the gui please download an example from the [HiB dataset here](https://drive.google.com/drive/folders/2PSi6jGKdfOyTVyvKBgs1ERCFe-PgGcTB?usp=sharing).

Please place the result in assets. Your resultant directory should look like this:

```bash
assets/
├── 042-02
│   ├── gtMap.jpg
│   ├── psuedo_rgb.png
│   ├── x.pt
│   └── y.pt
└── example.gif
```

Then run:
```bash
python gui.py
```

![gui example](./assets/example.gif)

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