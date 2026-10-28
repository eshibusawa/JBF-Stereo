# JBF-Stereo
***JBF-Stereo*** is an implementation for disparity refinement by using joint bilateral filtering (JBF).
The refinement filter consists of joint bilateral filtering and joint nearest filtering, and both filters are CUDA-based GPU implementation.

## Result of disparity refinement by using Joint Bilateral Filter
<img src="data/teddy/im2.png" width="237px"/><img src="imgs/disparity_block_matching.png" width="237px"/><img src="imgs/disparity_refined.png" width="237px"/><img src="imgs/disparity_gt.png" width="237px"/>

## Result of PatchMatch Stereo
<img src="data/teddy/im2.png" width="237px"/><img src="imgs/disparity_pm.png" width="237px"/><img src="imgs/disparity_pm.webp" width="237px"/>

see more detail for [PatchMatch](./Python/PM/README.md).

## Result of ELAS (Efficient Large-Scale Stereo Matching)
<img src="data/conesH/im2.png" width="237px"/><img src="imgs/disparity_elas_l.png" width="237px"/><img src="data/conesH/im6.png" width="237px"/><img src="imgs/disparity_elas_r.png" width="237px"/>

see more detail for [ELAS](./Python/ELAS/README.md).

## Result of TGV (Total Generalized Variation)
<img src="data/teddy/im2.png" width="237px"/><img src="imgs/disparity_tgv.png" width="237px"/><img src="imgs/disparity_tgv.webp" width="237px"/>

see more detail for [TGV](./Python/TGV/README.md).

## Result of CVF and IFM
<img src="data/teddy/im2.png" width="237px"/><img src="imgs/disparity_cvf.png" width="237px"/><img src="imgs/disparity_ifm.png" width="237px"/><img src="imgs/disparity_ifm.webp" width="237px"/>

CVF (cost-volume filtering with the guided filter), IFM (in-loop feedback matching, the final result) and the refined disparity of every pass of IFM.
see more detail for [CVF and IFM](./Python/CVF/README.md).

## Requirements
***JBF-Stereo*** requires an NVIDIA GPU with a CUDA driver and conda (Miniconda / Anaconda).
The following libraries are installed from conda by [Python/environment_min.yaml](./Python/environment_min.yaml):
+ cupy
+ opencv
+ scipy
+ pytest (only for testing)
```sh
conda env create -f Python/environment_min.yaml
conda activate jbf-stereo-20260921
```

## Usage
```sh
cd Python
# compute disparity using block matching and apply JBF, and CVF, IFM, PM, TGV, ELAS, and write the images (turbo colormap)
python stereo_main.py
```
