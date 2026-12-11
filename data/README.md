# Data

The study uses the segmentation split of PASCAL VOC 2012: 1,464 training and 1,449 validation images with
pixel-level labels for 20 object classes and background. The 10,582-image augmented set is not used.

The dataset is not included in this repository. Download it from the repository root with

```bash
bash scripts/download_voc.sh
```

which places the official archive `VOCtrainval_11-May-2012.tar` here, checks its MD5 checksum
(`6cd6e144f989b92b3379bac3b3de84fd`), and extracts it. The notebooks search `data/` (and `/kaggle/input`) for a folder
that contains

```
VOC2012/
├── ImageSets/Segmentation/train.txt   # 1,464 ids
├── ImageSets/Segmentation/val.txt     # 1,449 ids
├── JPEGImages/
└── SegmentationClass/                 # palette PNGs; 255 marks boundaries and is ignored
```

and check both image counts before training.

**Terms of use.** The VOC 2012 data include images obtained from Flickr; their use must respect the Flickr terms of
use. Cite the dataset as

> M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, "The PASCAL visual object classes (VOC)
> challenge," *Int. J. Comput. Vis.*, vol. 88, no. 2, pp. 303–338, 2010.
