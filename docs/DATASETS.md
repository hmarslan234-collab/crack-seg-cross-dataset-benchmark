# Datasets

The benchmark uses three public crack-segmentation datasets. None of them is redistributed in this repository. The notebook downloads each dataset from its original source and converts it to a common image and mask format.

| Dataset | Surface | Images | Source | Terms stated by the source |
|---|---|---|---|---|
| CFD (CrackForest) | Road pavement | 118 | https://github.com/cuilimeng/CrackForest-dataset | Available for non-commercial research purposes only |
| DeepCrack | Pavement and concrete | 537 | https://github.com/yhlleo/DeepCrack | Restricted to non-commercial research and educational purposes |
| SegCODEBRIM | Bridge concrete | 441 crops | https://zenodo.org/records/10071534 | MIT License |

The terms above were read from the source pages in December 2026. Check the current terms before reusing any data.

## Citations

- CFD: Y. Shi, L. Cui, Z. Qi, F. Meng and Z. Chen, "Automatic road crack detection using random structured forests," IEEE Transactions on Intelligent Transportation Systems, vol. 17, no. 12, 2016. The repository also asks for L. Cui et al., "Pavement distress detection using random decision forests," International Conference on Data Science, Springer, 2015.
- DeepCrack: Y. Liu, J. Yao, X. Lu, R. Xie and L. Li, "DeepCrack: A deep hierarchical feature learning architecture for crack segmentation," Neurocomputing, vol. 338, pp. 139-153, 2019. https://doi.org/10.1016/j.neucom.2019.01.036
- SegCODEBRIM: Jaziri, Mundt, Fernandez Rodriguez and Ramesh, "Designing a Hybrid Neural System to Learn Real-world Crack Segmentation from Fractal-based Simulation," WACV 2024.

## Conversion rules applied by the notebook

- **CFD.** Masks are taken from the `Segmentation` field of the `.mat` ground-truth files. Label 2 is crack, everything else is background.
- **DeepCrack.** The original `train` and `test` folders are merged. Mask pixels above the threshold found in the data (127 for 8-bit masks) are crack. Source-photo groups are derived from the file names, and one confirmed duplicate pair is merged into a single group.
- **SegCODEBRIM.** The stored images and masks have a one-pixel bright-green border on the first row and the first column. It is cropped from both before conversion. Crack pixels are those with all colour channels above 127. Tiles from the same source photograph form one group.
- **All datasets.** Images and masks are resized so that the short side is 384 px and stored in a cache. The original sizes are 480 x 320 (CFD), 544 x 384 (DeepCrack) and 1499 x 843 (SegCODEBRIM), so SegCODEBRIM is downscaled by about 2.2 times. Crack widths reported in the paper are measured at this working scale.

## Split files

`splits/splits_v1.csv` lists every image with its dataset, name, photo group and split (70 % train, 10 % validation, 20 % test, seed 42, assigned per photo group). Images per split are CFD 83/12/23, DeepCrack 381/56/100 and SegCODEBRIM 312/41/88. The file contains names and counts only, so the images can be matched after downloading the datasets from their sources.
