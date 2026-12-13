# Convolutional Neural Networks (CNN): Theory with Short Code

## Contents
1. What is a CNN?
2. Images as tensors
3. Convolution operation
4. Stride, padding and output size
5. Activation functions
6. Pooling
7. Flattening and fully connected layers
8. Output layer and loss
9. Backpropagation
10. A complete CNN in PyTorch
11. Types of convolution
12. Overfitting and regularization
13. Evaluation metrics
14. Famous architectures
15. Quick revision

---

## 1. What is a CNN?

A CNN is a neural network designed for grid-like data such as images. It learns small filters that detect patterns, and reuses each filter across the whole image.

```
Input → [Conv → ReLU → Pool] × N → Flatten → Fully Connected → Output
```

**Why not use only fully connected layers?**

| Idea | Meaning |
|---|---|
| Local connectivity | Each neuron looks at a small region |
| Weight sharing | The same filter is used at every position |
| Feature hierarchy | Edges → textures → parts → objects |

For a 32×32×3 input and a 32×32×10 output:

- Conv layer with ten 5×5 filters: (5×5×3 + 1) × 10 = **760** parameters
- Fully connected layer: 3072 × 10240 + 10240 = **31,467,520** parameters

---

## 2. Images as tensors

A grayscale image has 1 channel. An RGB image has 3. PyTorch uses the order `(batch, channels, height, width)`.

```python
import torch
x = torch.randn(8, 3, 32, 32)   # 8 RGB images of 32x32
print(x.shape)
```

---

## 3. Convolution operation

A filter (kernel) slides over the input. At each position, we multiply element by element and add the results.

```python
import numpy as np

def conv2d(x, k):
    f = k.shape[0]
    h, w = x.shape[0] - f + 1, x.shape[1] - f + 1
    out = np.zeros((h, w))
    for i in range(h):
        for j in range(w):
            out[i, j] = np.sum(x[i:i+f, j:j+f] * k)
    return out

x = np.array([[10, 10, 0, 0]] * 4)
k = np.array([[1, 0, -1]] * 3)    # vertical edge filter
print(conv2d(x, k))               # [[30. 30.] [30. 30.]]
```

**Notes**
- The output is called a **feature map**.
- One filter produces one output channel.
- A filter spans all input channels: with RGB input, a "3×3 filter" is really 3×3×3.
- Filter values are **learned** during training.
- Deep learning libraries actually compute *cross-correlation* (no kernel flip), but call it convolution.

---

## 4. Stride, padding and output size

- **Stride (s):** how many pixels the filter moves each step.
- **Padding (p):** extra pixels (usually zeros) added around the border.

```
Output = floor((n + 2p − f) / s) + 1
```

| Type | Padding | Effect |
|---|---|---|
| Valid | p = 0 | Output shrinks |
| Same | p = (f − 1) / 2 | Output size = input size (when s = 1 and f is odd) |

Without padding, the output keeps shrinking and border pixels are used less often than central ones.

```python
import torch.nn as nn

x = torch.randn(1, 1, 8, 8)
print(nn.Conv2d(1, 1, 3)(x).shape)                       # 6x6
print(nn.Conv2d(1, 1, 3, padding=1)(x).shape)            # 8x8
print(nn.Conv2d(1, 1, 3, stride=2, padding=1)(x).shape)  # 4x4
```

---

## 5. Activation functions

Activations add non-linearity. Without them, stacked layers behave like a single linear layer.

| Function | Formula | Common use |
|---|---|---|
| ReLU | max(0, x) | Default for hidden layers |
| Leaky ReLU | x if x > 0, else a·x | Avoids "dead" neurons |
| Tanh | range −1 to 1 | Less common in CNNs |
| Sigmoid | 1 / (1 + e^−x) | Binary or multi-label output |
| Softmax | e^zi / Σ e^zj | Multi-class output |

```python
t = torch.tensor([-2.0, 0.0, 3.0])
print(torch.relu(t))              # tensor([0., 0., 3.])
print(nn.LeakyReLU(0.1)(t))       # tensor([-0.2000, 0.0000, 3.0000])
```

---

## 6. Pooling

Pooling reduces height and width, keeps the number of channels, and has **no learnable parameters**.

```
Output = floor((n − f) / s) + 1
```

```python
import torch.nn.functional as F

m = torch.tensor([[1., 4., 2., 0.],
                  [3., 8., 1., 5.],
                  [6., 2., 9., 3.],
                  [0., 4., 7., 1.]]).reshape(1, 1, 4, 4)

print(F.max_pool2d(m, 2))             # [[8, 5], [6, 9]]
print(F.avg_pool2d(m, 2))             # [[4, 2], [3, 5]]
print(F.adaptive_avg_pool2d(m, 1))    # global average: 3.5
```

- **Max pooling** keeps the strongest response.
- **Average pooling** keeps the overall response.
- **Global pooling** turns each channel into one number.
- Pooling gives some tolerance to small shifts, not complete shift invariance.
- The trade-off is loss of spatial detail.

---

## 7. Flattening and fully connected layers

Flattening converts feature maps into a vector. A fully connected (dense) layer connects every input to every output.

```
z = W·x + b
a = f(z)
Parameters = inputs × outputs + outputs
```

```python
x = torch.randn(8, 12, 16, 16)
flat = torch.flatten(x, 1)          # (8, 3072)
print(nn.Linear(3072, 10)(flat).shape)   # (8, 10)
```

FC layers combine features for the final decision. They have many parameters and can overfit. Many modern networks use global average pooling to shrink them.

---

## 8. Output layer and loss

For multi-class classification, softmax turns scores (logits) into probabilities, and cross-entropy measures the error.

```
L = − Σ y · log(ŷ)
```

```python
logits = torch.tensor([[2.0, 1.0, 0.1]])
print(logits.softmax(dim=1))     # about [0.66, 0.24, 0.10]
loss = nn.CrossEntropyLoss()(logits, torch.tensor([0]))
print(loss)                      # about 0.417
```

`nn.CrossEntropyLoss` applies softmax internally, so pass raw logits to it.

---

## 9. Backpropagation

Training repeats four steps:

1. **Forward pass:** compute predictions.
2. **Loss:** compare predictions with true labels.
3. **Backward pass:** apply the chain rule to get gradients.
4. **Update:** `w = w − η · ∂L/∂w`, where η is the learning rate.

For a conv layer `O = I ⋆ K + b` (⋆ = cross-correlation), with upstream gradient `G = ∂L/∂O`:

- `∂L/∂K = I ⋆ G` (slide G over the input)
- `∂L/∂b = sum of G`
- `∂L/∂I` = full convolution of G with K (here the kernel is effectively rotated by 180°)

For ReLU, the gradient passes where the input is positive and is zero where it is negative.
For max pooling, the gradient goes only to the position that held the maximum.

```python
x = torch.tensor([[[[1., 2.], [3., 4.]]]])
k = torch.ones(1, 1, 2, 2, requires_grad=True)
out = F.conv2d(x, k)
out.sum().backward()
print(k.grad)        # equals x: [[1, 2], [3, 4]]
```

| Problem | Cause | Common fixes |
|---|---|---|
| Vanishing gradient | Gradients become tiny | ReLU, batch norm, skip connections |
| Exploding gradient | Gradients become huge | Gradient clipping, lower learning rate |
| Dying ReLU | Neuron always outputs 0 | Leaky ReLU, lower learning rate |

---

## 10. A complete CNN in PyTorch

For 28×28 grayscale images with 10 classes (for example, MNIST).

```python
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16x14x14
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32x7x7
    nn.Flatten(),                                                 # 1568
    nn.Linear(1568, 128), nn.ReLU(),
    nn.Linear(128, 10)
)
print(sum(p.numel() for p in model.parameters()))   # 206922
```

Training on MNIST (needs `torchvision`; downloads the data on first run):

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

data = datasets.MNIST("data", train=True, download=True,
                      transform=transforms.ToTensor())
loader = DataLoader(data, batch_size=64, shuffle=True)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(3):
    for images, labels in loader:
        loss = loss_fn(model(images), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(epoch, loss.item())
```

---

## 11. Types of convolution

| Type | Idea | Benefit |
|---|---|---|
| Standard 2D | Filter covers all channels | General purpose |
| 1×1 | Mixes channels only | Changes channel count cheaply |
| Depthwise separable | Per-channel filter, then 1×1 | Far fewer parameters |
| Dilated (atrous) | Gaps inside the kernel | Larger receptive field |

```python
std = nn.Conv2d(32, 64, 3, bias=False)                    # 18432 params
dw  = nn.Conv2d(32, 32, 3, groups=32, bias=False)         # 288
pw  = nn.Conv2d(32, 64, 1, bias=False)                    # 2048
dil = nn.Conv2d(32, 64, 3, dilation=2, padding=2)         # covers 5x5
```

---

## 12. Overfitting and regularization

Overfitting means good performance on training data but poor performance on new data.

- **Data augmentation:** flips, crops, rotations
- **Dropout:** randomly switches off units during training
- **Weight decay (L2):** discourages large weights
- **Early stopping:** stop when validation loss stops improving
- **Transfer learning:** start from a pretrained model
- **Batch normalization:** mainly stabilizes training, with a mild regularizing effect

```python
drop = nn.Dropout(0.5)
bn = nn.BatchNorm2d(16)
# model.train() during training, model.eval() during testing
```

---

## 13. Evaluation metrics

| Metric | Meaning |
|---|---|
| Accuracy | Correct predictions / all predictions |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 score | 2PR / (P + R) |

For imbalanced classes, do not rely on accuracy alone.

---

## 14. Famous architectures

| Model | Key idea |
|---|---|
| LeNet (1998) | Early CNN for handwritten digits |
| AlexNet (2012) | ReLU, dropout, GPUs; won ImageNet |
| VGG (2014) | Deep stacks of 3×3 filters |
| GoogLeNet (2014) | Inception modules, multiple scales |
| ResNet (2015) | Skip connections for very deep networks |

**Applications:** image classification, object detection, segmentation, video analysis, medical imaging.

**Limitations:** needs a lot of data and compute, and its predictions can be hard to interpret.

---

## 15. Quick revision

1. **What does a conv layer do?** Extracts local features using learned filters.
2. **Why padding?** To control output size and keep border information.
3. **Why ReLU?** Non-linearity with cheap, stable gradients for positive values.
4. **Does pooling have weights?** No.
5. **Conv vs FC?** Conv shares weights and keeps spatial layout; FC connects everything.
6. **What does backpropagation compute?** Gradients of the loss for every parameter.
