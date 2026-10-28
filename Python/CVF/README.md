# CVF and IFM
***CVF and IFM*** are GPU implementations (CuPy) of Cost-Volume Filtering (CVF) [[1]](#ref1) and In-loop Feedback Matching (IFM) [[2]](#ref2)[[3]](#ref3) for rectified stereo images.
CVF aggregates the matching cost of every disparity with the guided filter [[4]](#ref4) and takes the disparity of the smallest cost (winner-take-all).
IFM aggregates the cost with a box filter, refines the disparity with the joint bilateral filter and the joint nearest filter of [Python/JBF](../JBF), and feeds the refined disparity back to the cost in a loop.

<img src="../../data/teddy/im2.png" width="237px"/><img src="../../imgs/disparity_cvf.png" width="237px"/><img src="../../imgs/disparity_ifm.png" width="237px"/><img src="../../imgs/disparity_gt.png" width="237px"/>

Left image of teddy, CVF, IFM, ground truth. On this pair (64 disparities) the fraction of the pixels with a ground truth (occlusions included, an invalid pixel counts as an error) whose disparity differs from it by more than 1 px is 16.99 % for CVF and 15.26 % for IFM.

## Usage
```python
# run in Python/CVF, in the environment of this repository
import cv2
import cupy as cp
import add_path
from cvf_stereo import CvfStereo, CvfStereoParameters
from ifm_stereo import IfmStereo, IfmStereoParameters

# (height, width, 3) uint8 BGR images of a rectified pair, the left image is the reference
left = cv2.imread('../../data/teddy/im2.png')
right = cv2.imread('../../data/teddy/im6.png')

p = CvfStereoParameters()
p.max_disparity = 63                                   # the disparities min_disparity (1) .. max_disparity
disparity_cvf = CvfStereo(p).compute_disparity(cp.asarray(left), cp.asarray(right), 1).get()   # int32

p = IfmStereoParameters()
p.num_disparities = 64                                 # the disparities 0 .. 63
passes = IfmStereo(p).compute_disparity(left, right)   # one dict per pass: 'wta', 'refined', 'invalid'
disparity_ifm = passes[-1]['final'].get()              # float32, sub-pixel
```

## Parts
| files | content |
|---|---|
| `box_filter.{py,cu}` | separable moving sum over a window, one compiled instance per radius |
| `guided_filter.{py,cu}` | guided filter [[4]](#ref4) with a 3-channel guide |
| `cost_volume.{py,cu}` | raw matching cost (truncated color and x-gradient differences) of one disparity, update of the winner |
| `cvf_stereo.py` | CVF; the aggregation can be replaced (the guided filter by default) |
| `ifm_stereo.py`, `ifm_cuda.cu` | the loop of IFM and its final stage (sub-pixel interpolation and binary range filter) |
| `stereo_post.{py,cu}`, `volume_analysis.{py,cu}` | invalid pixels (left-right check, uniqueness, speckles by [CCL](../ELAS/ccl.py), reliability), scanline fill, analysis of a cost volume |

## Notes
* The following settings of IFM are not given in [[2]](#ref2)[[3]](#ref3) and were chosen on the four Middlebury 2003 pairs (tsukuba, venus, teddy, cones): the weights and truncations of the raw cost, the thresholds of the invalid pixels, `sigma_space`, `sigma_range`, the feedback `tau` and the window of the binary range filter. Other data may need other values.
* The invalid pixels are found by a reliability (agreement of a disparity with its neighbors, invalid below a threshold) in place of the continuous weight map of [[2]](#ref2), because the joint bilateral filter here takes the weights 1 and 0 only.
* The defaults of `joint_bilateral_filter_parameters` are for the refinement of the block matching of OpenCV (`cv2.StereoBM`) on teddy: window radius 9, `sigma_space` 9, `sigma_range` 10, and the outside of the image treated as invalid pixels.

## Reference
1. <a id="ref1"></a>Rhemann, C., Hosni, A., Bleyer, M., Rother, C., & Gelautz, M. (2011). Fast cost-volume filtering for visual correspondence and beyond. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (pp. 3017-3024).
1. <a id="ref2"></a>Matsuo, T., Fujita, S., Fukushima, N., & Ishibashi, Y. (2015). Efficient edge-awareness propagation via single-map filtering for edge-preserving stereo matching. In Proceedings of SPIE 9393 (pp. 93930S-1-93930S-8).
1. <a id="ref3"></a>Fujita, S., Nakamura, M., Matsuo, T., & Fukushima, N. (2016). デプスマップ精度改善フィルタのフィードバックによるコストボリュームステレオマッチング [Cost volume stereo matching by feedback of refinement image]. 電子情報通信学会論文誌 D [IEICE Transactions on Information and Systems (Japanese edition)], J99-D(9), 892-894. https://doi.org/10.14923/transinfj.2016IEL0002 (In Japanese)
1. <a id="ref4"></a>He, K., Sun, J., & Tang, X. (2010). Guided image filtering. In European Conference on Computer Vision (pp. 1-14).
