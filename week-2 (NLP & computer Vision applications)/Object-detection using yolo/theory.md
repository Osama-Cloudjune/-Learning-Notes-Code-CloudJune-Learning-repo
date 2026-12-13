# YOLO Object Detection: In-Depth Theory

## Contents
1. Computer vision tasks
2. Detector ke types
3. YOLO ka core idea
4. CNN basics
5. Architecture
6. Bounding box, IoU aur NMS
7. Anchor-based vs anchor-free
8. Loss functions
9. Training
10. Evaluation metrics
11. YOLO ka evolution
12. YOLO26
13. Limitations aur common problems
14. Interview questions

---

## 1. Computer vision tasks

| Task | Sawaal | Output |
|---|---|---|
| Classification | Image me kya hai? | Ek label |
| Localization | Ek object kahan hai? | Label + 1 box |
| Object detection | Kaun-kaun se objects, kahan? | Kai labels + boxes |
| Semantic segmentation | Har pixel kis class ka? | Class mask |
| Instance segmentation | Har object ke exact pixels? | Har object ka alag mask |

Detection mushkil hai kyunki objects ki sankhya pehle se pata nahi hoti, unke size alag hote hain, aur wo ek dusre ko dhak sakte hain (occlusion).

---

## 2. Detector ke types

**Two-stage detectors** (R-CNN, Fast R-CNN, Faster R-CNN):
1. Pehle "region proposals" banate hain, yaani wo jagah jahan object ho sakta hai.
2. Phir har proposal ko classify aur refine karte hain.

**One-stage detectors** (YOLO, SSD, RetinaNet): ek hi pass me boxes aur classes predict karte hain.

Traditionally two-stage zyada accurate aur slow the, one-stage fast. Modern one-stage models ne accuracy ka ye gap kaafi kam kar diya hai.

---

## 3. YOLO ka core idea

YOLOv1 ne detection ko ek **single regression problem** ki tarah dekha: image andar, boxes aur probabilities bahar.

### Grid system (YOLOv1)
- Image ko `S × S` grid me baanta jaata hai.
- Jis cell me object ka **center** girta hai, wahi us object ke liye zimmedar hota hai.
- Har cell `B` boxes predict karta hai, har box me `x, y, w, h, confidence`.
- Har cell `C` class probabilities bhi predict karta hai.

Output tensor:

```
S × S × (B × 5 + C)
```

Pascal VOC ke liye `S=7, B=2, C=20`, to output `7 × 7 × 30` hota hai.

```
Confidence = P(object) × IoU(predicted, truth)
Class score = P(class | object) × Confidence
```

Naye YOLO versions multi-scale grids use karte hain aur ye v1 wala exact format follow nahi karte, par "dense prediction" ka idea wahi hai.

---

## 4. CNN basics

- **Convolution:** Chhota filter (jaise 3×3) image par slide hoke pattern dhoondta hai.
- **Stride:** Filter kitne pixel aage badhta hai. Stride 2 se size aadha ho jaata hai.
- **Activation (SiLU, ReLU):** Non-linearity laata hai, jisse complex patterns seekhe ja sakein.
- **Batch Normalization:** Training ko stable aur fast karta hai.
- **Feature map:** Filter ka output. Shuru ki layers edges seekhti hain, gehri layers object parts.
- **Receptive field:** Image ka kitna hissa ek output value ko affect karta hai.
- **Residual connection:** Input ko aage jod dena, jisse deep network train ho paata hai.

---

## 5. Architecture

```
Image → Backbone → Neck → Head → Boxes + Classes
```

### Backbone
Features extract karta hai. Examples: Darknet-53, CSPDarknet. **CSP (Cross Stage Partial)** feature map ko do hisson me baant kar computation bachata hai.

### Neck
Alag scales ke features jodta hai.
- **FPN:** Upar (deep, semantic) se neeche (detail wali) layers tak information.
- **PAN:** Wapas neeche se upar, taaki location ki detail bhi pahunche.
- **SPPF:** Alag-alag receptive field ka context ek saath.

### Head
Final predictions. Modern YOLO me **decoupled head** hota hai: box aur class ke liye alag branches.

### Multi-scale detection (640×640 input)

| Level | Stride | Grid | Kiske liye |
|---|---|---|---|
| P3 | 8 | 80×80 | Chhote objects |
| P4 | 16 | 40×40 | Medium |
| P5 | 32 | 20×20 | Bade |

Total locations: 6400 + 1600 + 400 = **8400**.

---

## 6. Bounding box, IoU aur NMS

### Box formats
- `xyxy`: top-left aur bottom-right corner
- `xywh`: center, width, height
- Label files me values normalized (0 se 1) hoti hain.

### IoU

```
IoU = Intersection Area / Union Area
```

**Example:** Box A = (0,0) se (10,10), Box B = (5,0) se (15,10)
- Intersection = 5 × 10 = 50
- Union = 100 + 100 − 50 = 150
- IoU = 50 / 150 = **0.33**

### IoU ke variants
- **GIoU:** Boxes overlap na karein tab bhi useful signal deta hai.
- **DIoU:** Centers ki doori bhi dekhta hai.
- **CIoU:** Overlap, center distance aur aspect ratio teeno.

### NMS
1. Low-confidence boxes hatao.
2. Sabse high score wala box chuno.
3. Usse zyada IoU (threshold se upar) wale same-class boxes hatao.
4. Bache hue boxes par repeat karo.

Problem: bheed me paas-paas ke asli objects bhi hat sakte hain, aur ye extra post-processing time leta hai.

---

## 7. Anchor-based vs anchor-free

**Anchor-based (v2 se v5, v7):** Pehle se tay shapes wale boxes (anchors) hote hain. Model unka offset seekhta hai. Anchors dataset ke hisaab se tune karne pad sakte hain.

**Anchor-free (jaise v8):** Har grid point seedha object ke chaaron edges tak ki doori (left, top, right, bottom) predict karta hai. Design simple hota hai aur anchor tuning nahi chahiye.

---

## 8. Loss functions

Loss batata hai ki prediction kitni galat hai.

```
Total Loss = λbox × Lbox + λcls × Lcls + (other terms)
```

- **Box loss:** Usually CIoU jaisa IoU-based loss, `1 − IoU` plus penalties.
- **Classification loss:** Binary Cross-Entropy.
- **Objectness loss:** Purane versions me "yahan object hai ya nahi".
- **DFL (Distribution Focal Loss):** v8 jaise models me box edge ko ek probability distribution ki tarah seekhta hai.

```
BCE = −[ y·log(p) + (1−y)·log(1−p) ]
```

### Label assignment
Training me tay karna padta hai ki kaunsi prediction kis ground truth ke liye zimmedar hai. **Task-Aligned Assignment** un predictions ko chunta hai jinka class score aur IoU dono achhe hon.

---

## 9. Training

### Basic cycle
1. Forward pass: predictions banao.
2. Loss calculate karo.
3. Backpropagation: gradients nikaalo.
4. Optimizer (SGD, AdamW) weights update kare.

### Important terms
- **Epoch:** Poore dataset ka ek round.
- **Batch size:** Ek update me kitni images.
- **Learning rate:** Har update ka step size. Bahut bada ho to loss bhaagta hai, bahut chhota ho to training slow.
- **Warmup:** Shuru me learning rate dheere badhana.
- **Early stopping:** Improvement ruk jaaye to training band.

### Data augmentation
- **Mosaic:** 4 images jod kar ek. Context aur chhote objects ki variety badhti hai.
- **MixUp:** Do images blend karna.
- **Flip, scale, HSV changes:** Model ko robust banata hai.

### Transfer learning
COCO par pretrained weights se shuru karo. Chhote dataset par bhi achhe results mil sakte hain. Chaaho to backbone ki layers **freeze** kar sakte ho.

### Overfitting vs underfitting

| | Train performance | Validation performance | Upay |
|---|---|---|---|
| Overfitting | Achhi | Kharab | Zyada data, augmentation |
| Underfitting | Kharab | Kharab | Bada model, zyada epochs |

---

## 10. Evaluation metrics

| Term | Matlab |
|---|---|
| TP | Sahi class, IoU threshold se upar |
| FP | Galat ya duplicate detection |
| FN | Asli object chhoot gaya |

```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 × P × R / (P + R)
```

**Example:** 10 asli objects, model ne 8 detect kiye, unme 6 sahi.
- Precision = 6/8 = 0.75
- Recall = 6/10 = 0.60
- F1 ≈ 0.67

- **AP:** Ek class ke Precision-Recall curve ke neeche ka area.
- **mAP:** Sab classes ke AP ka average.
- **mAP50:** IoU threshold 0.5.
- **mAP50-95:** 0.5 se 0.95 tak (0.05 step) ka average.
- **FPS / latency:** Speed.

**Confidence threshold trade-off:** badhaoge to aam taur par precision badhegi aur recall ghatega.

---

## 11. YOLO ka evolution

| Version | Saal | Main idea |
|---|---|---|
| v1 | 2016 | Single-shot grid detection |
| v2 | 2017 | Anchors, batch norm |
| v3 | 2018 | Darknet-53, 3 scales |
| v4 | 2020 | CSP, Mosaic |
| v5 | 2020 | PyTorch, aasaan use |
| v6 | 2022 | Industrial speed focus |
| v7 | 2022 | E-ELAN, trainable bag-of-freebies |
| v8 | 2023 | Anchor-free, multiple tasks |
| v9 | 2024 | PGI aur GELAN |
| v10 | 2024 | NMS-free training |
| YOLO11 | 2024 | Efficient blocks |
| v12 | 2025 | Attention-centric design |
| YOLO26 | 2026 | End-to-end, edge focus |

Alag versions alag teams ne banaye hain, isliye bada number hamesha "har kaam me behtar" nahi hota. Apne data par compare karo.

---

## 12. YOLO26

- **NMS-free inference:** Model seedha final detections de sakta hai.
- **DFL hataya gaya:** Head simple aur export aasaan.
- **ProgLoss:** Training ke dauraan loss ka balance badalta hai.
- **STAL:** Chhote objects ko bhi theek se labels assign karne par focus.
- **MuSGD optimizer:** SGD aur Muon ke ideas ka mix.

---

## 13. Limitations aur common problems

- Bahut chhote objects mushkil: `imgsz` badhao ya image ko tiles me todo.
- Bheed aur occlusion: us tarah ka data training me daalo.
- Class imbalance: kam wali class ke examples badhao.
- Domain shift: din ka data, raat me test karoge to performance girega.
- Sirf wahi classes pehchanta hai jin par train hua hai (open-vocabulary models alag hote hain).

---

## 14. Interview questions

1. **YOLO fast kyun hai?** Alag proposal stage nahi, ek hi forward pass.
2. **IoU kya hai?** Overlap area divided by union area.
3. **NMS kyun chahiye?** Duplicate boxes hatane ke liye.
4. **mAP50 aur mAP50-95 me farak?** Dusra zyada strict IoU thresholds bhi check karta hai.
5. **Anchor-free ka fayda?** Anchor tuning nahi, simple head.
6. **Multi-scale detection kyun?** Alag size ke objects pakadne ke liye.
7. **Precision aur recall kab important?** False alarm mehenga ho to precision, object chhootna mehenga ho to recall.
