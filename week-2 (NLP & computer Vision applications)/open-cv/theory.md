# OpenCV Theory: Short and Clear

> Read this first, then use the cheatsheet and notebook for code.

## 1. What is OpenCV?
**OpenCV** (Open Source Computer Vision Library) is a free library for image processing, video analysis, and computer vision. It is written in C++ with Python bindings (`cv2`), is cross-platform, and works with TensorFlow and PyTorch.

**Pipeline:** Read -> Preprocess -> Analyze -> Output
`imread` -> resize / gray / blur -> threshold / edges / contours / features -> draw / save / show

## 2. Image Basics
- An image is a **NumPy array**: `(height, width, channels)`, usually `uint8` (0 to 255).
- **Pixel** = smallest unit. Color images have 3 channels, grayscale has 1.
- OpenCV uses **BGR** order, not RGB. Convert before using Matplotlib: `cv2.COLOR_BGR2RGB`.
- Coordinates: `img[y, x]` (row first). Drawing functions use `(x, y)`.

## 3. Color Spaces

| Space | Channels | Use |
|---|---|---|
| BGR / RGB | Blue, Green, Red | Display, storage |
| Grayscale | Intensity | Edges, thresholding, face detection (less data) |
| HSV | Hue (0-179), Saturation, Value (0-255) | Color detection, since color is separate from brightness |
| LAB | Lightness, a, b | Perceptual color difference |
| CMYK | Cyan, Magenta, Yellow, Black | Printing only (not used in OpenCV) |

**Gray formula:** `Gray = 0.299 R + 0.587 G + 0.114 B` (the eye is most sensitive to green).
**Red in HSV** wraps around the hue circle (0-10 and 170-180), so use two ranges.

## 4. Geometric Transformations
All use a matrix with `cv2.warpAffine` (2x3 matrix).

| Operation | Idea |
|---|---|
| Resize | Change size. `INTER_AREA` to shrink, `INTER_CUBIC` to enlarge |
| Translation | Shift by (tx, ty): `[[1,0,tx],[0,1,ty]]` |
| Rotation | Around a center by an angle (`getRotationMatrix2D`) |
| Shearing | Skew along an axis, keeps area |
| Flip / Crop | Mirror, or slice `img[y1:y2, x1:x2]` |
| Pyramid | Repeated down or up sampling (multi-scale analysis) |

## 5. Arithmetic and Bitwise Operations
- `add` clips at 255 (saturates), `subtract` clips at 0. NumPy `+` wraps around instead.
- `addWeighted` = `a*img1 + b*img2 + gamma` for blending.
- **Bitwise** AND, OR, XOR, NOT work on bits and are mainly used with **masks** (white = keep, black = remove).

## 6. Intensity Transformations
Change pixel values with a function `s = T(r)`:
- **Negative:** `s = 255 - r`
- **Log:** `s = c * log(1 + r)` brightens dark regions
- **Gamma:** `s = c * r^gamma` (gamma < 1 brighter, gamma > 1 darker)
- **Contrast stretching:** map a chosen range to 0-255
- **Histogram equalization / CLAHE:** spread intensities evenly for better contrast (CLAHE works locally)

**Histogram** = count of pixels per intensity. A narrow histogram means low contrast.

## 7. Filtering and Blurring
Blurring = average neighbor pixels using a **kernel** (low-pass filter). It removes noise but loses detail.

| Filter | Best for |
|---|---|
| Box / Average | Simple smoothing |
| **Gaussian** | General noise reduction (closer pixels weigh more) |
| **Median** | Salt-and-pepper noise (keeps edges) |
| **Bilateral** | Smoothing while keeping edges sharp (slower) |
| Non-local means | Strong denoising of color images |

## 8. Thresholding
Converts gray to **binary** (black and white) to separate object from background.
- **Simple:** one global value
- **Adaptive:** value per local region (uneven light)
- **Otsu:** picks the best global value automatically (works best when the histogram has two peaks)

## 9. Edge Detection
An **edge** is a sharp change in intensity (high gradient).
- **Sobel:** first derivative along x or y
- **Laplacian:** second derivative
- **Canny (best):** blur -> gradient -> non-maximum suppression -> double threshold + hysteresis

## 10. Morphological Operations
Work on binary images with a **kernel** (structuring element).

| Operation | Effect |
|---|---|
| Erosion | Shrinks objects, removes small specks |
| Dilation | Grows objects, fills gaps |
| Opening | Erosion then dilation, removes noise |
| Closing | Dilation then erosion, fills holes |
| Gradient | Dilation minus erosion, gives outline |

## 11. Contours and Shapes
A **contour** is a curve joining boundary points of an object (works best on binary images).
Common steps: `threshold` -> `findContours` -> filter with `contourArea` -> `approxPolyDP` (count corners: 3 = triangle, 4 = rectangle, many = circle) -> `boundingRect` / `moments` (box, centroid).

## 12. Feature Detection and Matching
- **Corners:** Harris, Shi-Tomasi (good for tracking)
- **Lines / Circles:** Hough transform (votes in parameter space)
- **Keypoints + descriptors:** **SIFT** (accurate, scale-invariant), **ORB** (fast and free)
- **Matching:** BFMatcher, then Lowe's ratio test (`best < 0.75 x second best`)
- **Homography + RANSAC:** aligns two images from matched points (image registration, stitching)
- **Template matching:** slides a small image over a bigger one and scores similarity

## 13. Object Detection
- **Haar Cascade:** fast classic detector (faces, smiles). Works on grayscale.
- Deep learning detectors (YOLO, SSD) can be run with `cv2.dnn`.

## 14. Segmentation
Splitting an image into meaningful regions: threshold + morphology, `connectedComponents`, **GrabCut** (foreground extraction inside a rectangle), **inpainting** (repairs damaged areas).

## 15. Video Processing
A video is a **sequence of frames** read in a loop: `VideoCapture` -> `read()` -> process -> `VideoWriter`.
- `duration = frame_count / fps`
- Lower FPS on write = slow motion. Reading in a separate thread = faster processing.
- Always call `release()` when done.

## 16. Motion and Tracking
- **Background subtraction:** running average or **MOG2**, then contours to find moving objects
- **Optical flow:** **Lucas-Kanade** (sparse points) and **Farneback** (every pixel)
- Frame differencing detects change between two frames.

## 17. Common Mistakes
1. Forgetting **BGR vs RGB** when plotting.
2. `imread` returns `None` for a wrong path, so always check it.
3. Using `cv2.imshow` in Colab (use `cv2_imshow` or Matplotlib).
4. Missing `waitKey()` so the window freezes or never shows.
5. Wrong data type after math (convert back to `uint8`).
6. Not converting to grayscale before Canny, Hough, or Haar cascades.
7. Passing `(y, x)` where `(x, y)` is expected in drawing functions.

## 18. Quick Learning Order
Basics -> Transformations -> Color spaces -> Arithmetic -> Filters -> Threshold and Edges -> Morphology -> Contours -> Features -> Video -> Tracking -> Projects
