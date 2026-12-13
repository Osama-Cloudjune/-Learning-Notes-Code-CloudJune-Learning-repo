# CNN Architectures: Theory Notes with Sample Code

Covers: LeNet-5, AlexNet, VGG-16, VGG-19, GoogLeNet/Inception, ResNet, MobileNet, U-Net, ViT.
All code is PyTorch and kept minimal so the core idea of each architecture is easy to see.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

---

## 0. Big Picture: How the Field Evolved

| Year | Model | Key idea | Main contribution |
|------|-------|----------|-------------------|
| 1998 | LeNet-5 | Conv + pooling + FC | Proved CNNs work (digit recognition) |
| 2012 | AlexNet | Deep CNN + ReLU + Dropout + GPUs | Started the deep learning era (ImageNet) |
| 2014 | VGG | Only 3x3 convs, very deep | Simplicity and depth |
| 2014 | GoogLeNet | Inception module (multi-scale branches) | Accuracy with far fewer parameters |
| 2015 | ResNet | Skip (residual) connections | Trained 100+ layer networks |
| 2015 | U-Net | Encoder-decoder + skip concatenation | Pixel-level segmentation |
| 2017 | MobileNet | Depthwise separable convs | Efficient models for mobile/edge |
| 2020 | ViT | Image as sequence of patches + Transformer | Removed convolutions entirely |

**Recurring themes:** going deeper, making training stable (ReLU, BatchNorm, skip connections), reducing compute (1x1 convs, depthwise convs), and reusing multi-scale features.

---

## 1. LeNet-5 (1998)

**Authors:** Yann LeCun et al. **Task:** handwritten digit recognition (MNIST).

### Theory
- Input: 32x32 grayscale image.
- Pattern: `Conv -> Pool -> Conv -> Pool -> Conv -> FC -> FC -> Output`.
- Uses **average pooling** (subsampling) and **tanh/sigmoid** activations.
- About **60K parameters**. It is tiny by modern standards.
- Established the core CNN recipe: local receptive fields, weight sharing, and spatial subsampling.

| Layer | Operation | Output shape |
|-------|-----------|--------------|
| Input | - | 1 x 32 x 32 |
| C1 | Conv 5x5, 6 filters | 6 x 28 x 28 |
| S2 | AvgPool 2x2 | 6 x 14 x 14 |
| C3 | Conv 5x5, 16 filters | 16 x 10 x 10 |
| S4 | AvgPool 2x2 | 16 x 5 x 5 |
| C5 | Conv 5x5, 120 filters | 120 x 1 x 1 |
| F6 | FC | 84 |
| Output | FC | 10 |

### Sample Code
```python
class LeNet5(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5), nn.Tanh(), nn.AvgPool2d(2),    # 32 -> 28 -> 14
            nn.Conv2d(6, 16, kernel_size=5), nn.Tanh(), nn.AvgPool2d(2),   # 14 -> 10 -> 5
            nn.Conv2d(16, 120, kernel_size=5), nn.Tanh(),                  # 5 -> 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = LeNet5()
print(model(torch.randn(2, 1, 32, 32)).shape)   # torch.Size([2, 10])
```

---

## 2. AlexNet (2012)

**Authors:** Krizhevsky, Sutskever, Hinton. Won ILSVRC 2012 by a large margin (top-5 error about 15.3% vs about 26% for the runner-up).

### Theory
- **8 learned layers:** 5 convolutional + 3 fully connected. About **60M parameters**.
- **ReLU** activation instead of tanh: much faster training.
- **Dropout** (0.5) in FC layers: reduces overfitting.
- **Data augmentation** (random crops, flips, color jitter).
- **Overlapping max pooling** (3x3 window, stride 2).
- **Local Response Normalization** (LRN). It is rarely used today and BatchNorm replaced it.
- Trained on **2 GPUs**, which made large-scale deep learning practical.

### Sample Code
```python
class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, stride=4, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),                                         # -> 27x27
            nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),                                         # -> 13x13
            nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),                                         # -> 6x6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

print(AlexNet()(torch.randn(1, 3, 224, 224)).shape)   # torch.Size([1, 1000])
```

---

## 3. VGG-16 and VGG-19 (2014)

**Authors:** Visual Geometry Group, Oxford (Simonyan and Zisserman). Runner-up in ILSVRC 2014.

### Theory
- **Only 3x3 convolutions** (stride 1, padding 1) and **2x2 max pooling** (stride 2).
- Why 3x3? Two stacked 3x3 convs have the same receptive field as one 5x5, and three stacked have the same as one 7x7. But they use **fewer parameters** and add **more non-linearity**.
- The number in the name is the count of weight layers (conv + FC):
  - **VGG-16:** 13 conv + 3 FC, about **138M parameters**
  - **VGG-19:** 16 conv + 3 FC, about **144M parameters**
- Channels double after each pooling stage: 64 -> 128 -> 256 -> 512 -> 512.
- **Drawback:** huge FC layers make it heavy in memory and slow. Still very popular as a feature extractor and for style transfer.

| Block | VGG-16 convs | VGG-19 convs | Channels |
|-------|--------------|--------------|----------|
| 1 | 2 | 2 | 64 |
| 2 | 2 | 2 | 128 |
| 3 | 3 | 4 | 256 |
| 4 | 3 | 4 | 512 |
| 5 | 3 | 4 | 512 |

### Sample Code (one builder for both)
```python
CFG = {
    "vgg16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
              512, 512, 512, "M", 512, 512, 512, "M"],
    "vgg19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M",
              512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}

def make_layers(cfg):
    layers, in_c = [], 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            layers += [nn.Conv2d(in_c, v, 3, padding=1), nn.ReLU(inplace=True)]
            in_c = v
    return nn.Sequential(*layers)

class VGG(nn.Module):
    def __init__(self, variant="vgg16", num_classes=1000):
        super().__init__()
        self.features = make_layers(CFG[variant])          # 224 -> 7 after 5 pools
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(4096, 4096), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

vgg16, vgg19 = VGG("vgg16"), VGG("vgg19")
print(vgg16(torch.randn(1, 3, 224, 224)).shape)    # torch.Size([1, 1000])
```

---

## 4. GoogLeNet / Inception (2014)

**Authors:** Szegedy et al. (Google). Winner of ILSVRC 2014 (top-5 error about 6.7%).

### Theory
- **Inception module:** run several filter sizes **in parallel** (1x1, 3x3, 5x5 and max-pool) on the same input and **concatenate** the outputs along the channel axis. The network learns which scale is most useful.
- **1x1 convolutions as bottlenecks:** placed before the expensive 3x3 and 5x5 convs to reduce channels, which sharply cuts computation.
- **22 layers deep** but only about **6.8M parameters**, roughly 20x fewer than VGG.
- **Global Average Pooling** replaces the big FC layers, which removes a huge number of parameters.
- **Auxiliary classifiers** (two extra classification heads in the middle) fight the vanishing gradient during training. They are dropped at inference.
- Later versions: Inception-v2/v3 (factorized convs, BatchNorm), v4 and Inception-ResNet.

### Sample Code
```python
def conv_relu(in_c, out_c, k, **kw):
    return nn.Sequential(nn.Conv2d(in_c, out_c, k, **kw), nn.ReLU(inplace=True))

class InceptionModule(nn.Module):
    def __init__(self, in_c, c1, c3_red, c3, c5_red, c5, pool_proj):
        super().__init__()
        self.b1 = conv_relu(in_c, c1, 1)
        self.b2 = nn.Sequential(conv_relu(in_c, c3_red, 1), conv_relu(c3_red, c3, 3, padding=1))
        self.b3 = nn.Sequential(conv_relu(in_c, c5_red, 1), conv_relu(c5_red, c5, 5, padding=2))
        self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), conv_relu(in_c, pool_proj, 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)

# Inception 3a from the paper: 192 channels in -> 64 + 128 + 32 + 32 = 256 out
block = InceptionModule(192, 64, 96, 128, 16, 32, 32)
print(block(torch.randn(1, 192, 28, 28)).shape)    # torch.Size([1, 256, 28, 28])
```

---

## 5. ResNet (Residual Network, 2015)

**Authors:** He et al. (Microsoft Research). Won ILSVRC 2015; the paper has been cited extremely widely.

### Theory
- **Degradation problem:** a plain network that is deeper can have *higher training error* than a shallower one. This is an optimization issue, not overfitting.
- **Residual learning:** instead of learning `H(x)` directly, learn the residual `F(x) = H(x) - x`, so the block outputs:

  `y = F(x) + x`

  The **skip (identity) connection** lets gradients flow straight through, and the block can easily learn the identity if extra depth isn't useful.
- **BatchNorm** after every conv.
- Two block types:
  - **BasicBlock** (ResNet-18/34): two 3x3 convs.
  - **Bottleneck** (ResNet-50/101/152): 1x1 (reduce) -> 3x3 -> 1x1 (expand).
- When shape changes (stride or channel count), the shortcut uses a **1x1 conv projection**.
- ResNet-50 has about **25.6M parameters**. Depth reached **152 layers** (and 1000+ in experiments).
- Residual connections are now everywhere (Transformers, U-Net variants, diffusion models).

### Sample Code
```python
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        # projection shortcut if the shape changes
        self.shortcut = nn.Identity()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))       # y = F(x) + x

print(BasicBlock(64, 128, stride=2)(torch.randn(1, 64, 56, 56)).shape)  # [1, 128, 28, 28]

# Full pretrained ResNet-50 in one line:
# from torchvision.models import resnet50, ResNet50_Weights
# model = resnet50(weights=ResNet50_Weights.DEFAULT)
```

---

## 6. MobileNet (2017 / 2018)

**Authors:** Howard et al. (Google). Designed for **mobile and embedded devices**.

### Theory
- **Depthwise Separable Convolution** splits a standard conv into two steps:
  1. **Depthwise conv:** one 3x3 filter per input channel (spatial filtering only).
  2. **Pointwise conv:** 1x1 conv that mixes channels.
- **Cost reduction** versus a standard conv: roughly `1/N + 1/D_k^2` (N = output channels, D_k = kernel size). For 3x3 kernels that is about **8-9x fewer computations**.
- **MobileNetV1:** stacks of depthwise separable blocks with BatchNorm + ReLU. It also has *width multiplier* and *resolution multiplier* hyperparameters to trade accuracy for speed.
- **MobileNetV2:** adds
  - **Inverted residual blocks:** expand (1x1) -> depthwise (3x3) -> project (1x1). This is narrow -> wide -> narrow, the opposite of ResNet's bottleneck.
  - **Linear bottlenecks:** no ReLU after the final projection, so information in low-dimensional space is preserved.
  - **ReLU6** activation (friendly to low-precision hardware).
  - About **3.4M parameters**.
- **MobileNetV3** adds neural architecture search, squeeze-and-excitation and h-swish.

### Sample Code
```python
class DepthwiseSeparableConv(nn.Module):          # MobileNetV1 block
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride, 1, groups=in_c, bias=False)  # depthwise
        self.bn1 = nn.BatchNorm2d(in_c)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)                          # pointwise
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x):
        x = F.relu6(self.bn1(self.dw(x)))
        return F.relu6(self.bn2(self.pw(x)))


class InvertedResidual(nn.Module):                # MobileNetV2 block
    def __init__(self, in_c, out_c, stride=1, expand=6):
        super().__init__()
        hidden = in_c * expand
        self.use_res = (stride == 1 and in_c == out_c)
        layers = []
        if expand != 1:
            layers += [nn.Conv2d(in_c, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6(True)]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(True),
            nn.Conv2d(hidden, out_c, 1, bias=False), nn.BatchNorm2d(out_c),   # linear bottleneck
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out

print(InvertedResidual(24, 24)(torch.randn(1, 24, 56, 56)).shape)   # [1, 24, 56, 56]
```

---

## 7. U-Net (2015)

**Authors:** Ronneberger, Fischer, Brox. Built for **biomedical image segmentation** with very little training data.

### Theory
- **Task:** semantic segmentation, meaning a class label for every pixel (output is an image, not a single label).
- **U-shaped encoder-decoder:**
  - **Encoder (contracting path):** repeated `[Conv-ReLU x2 -> MaxPool]`; spatial size shrinks, channels grow. It captures *context* (what is in the image).
  - **Bottleneck:** deepest feature layer.
  - **Decoder (expanding path):** `[Upsample / ConvTranspose -> concat skip -> Conv-ReLU x2]`; recovers spatial size. It captures *localization* (where).
- **Skip connections by concatenation:** encoder features are concatenated with decoder features at the same resolution. This brings back fine spatial detail lost during downsampling (different from ResNet, which *adds*).
- Works well with few images thanks to heavy **data augmentation** (elastic deformations).
- Widely used in medical imaging, satellite imagery, and as the backbone of **diffusion models** (e.g. Stable Diffusion's denoiser).
- Common losses: Dice loss, BCE, or a combination.

### Sample Code
```python
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(True),
        )
    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_c=1, num_classes=1, base=64):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        # Encoder
        self.enc1 = DoubleConv(in_c, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        # Bottleneck
        self.bottleneck = DoubleConv(base * 8, base * 16)
        # Decoder
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))    # skip connection (concat)
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

print(UNet()(torch.randn(1, 1, 256, 256)).shape)   # torch.Size([1, 1, 256, 256])
```

---

## 8. ViT: Vision Transformer (2020)

**Paper:** "An Image is Worth 16x16 Words" (Dosovitskiy et al., Google).

### Theory
- Applies a standard **Transformer encoder** directly to images, with **no convolutions** in the backbone.
- **Pipeline:**
  1. **Patchify:** split the image into fixed-size patches (e.g. 16x16). A 224x224 image gives 14x14 = **196 patches**.
  2. **Linear projection:** flatten each patch and project to a `D`-dim embedding (implemented as a strided conv).
  3. **[CLS] token:** a learnable vector prepended to the sequence. Its final state is used for classification.
  4. **Position embeddings:** learnable vectors added so the model knows patch order/location.
  5. **Transformer encoder** (L layers): each layer = `LayerNorm -> Multi-Head Self-Attention -> residual -> LayerNorm -> MLP (GELU) -> residual`.
  6. **Classification head:** MLP on the [CLS] output.
- **ViT-Base/16:** 12 layers, hidden size 768, 12 heads, about **86M parameters**.
- **Inductive bias:** CNNs have built-in locality and translation equivariance; ViT has almost none, so it needs **large-scale pretraining** (ImageNet-21k, JFT-300M) to beat CNNs. On small datasets, CNNs often win unless you use strong augmentation or pretrained weights.
- **Strengths:** global attention from the first layer, great scaling with data and compute, and it is the base for CLIP, SAM, DINO, and many multimodal models.
- **Weakness:** self-attention cost is quadratic in the number of patches.
- Variants: DeiT (data-efficient training), Swin Transformer (shifted windows, hierarchical), MAE (masked pretraining).

### Sample Code
```python
class ViT(nn.Module):
    def __init__(self, img_size=224, patch=16, in_c=3, num_classes=1000,
                 dim=768, depth=12, heads=12, mlp_dim=3072, dropout=0.0):
        super().__init__()
        num_patches = (img_size // patch) ** 2
        # 1) Patch embedding (conv with kernel = stride = patch size)
        self.patch_embed = nn.Conv2d(in_c, dim, kernel_size=patch, stride=patch)
        # 2) [CLS] token + 3) position embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # 4) Transformer encoder (pre-norm)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=mlp_dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        # 5) Classification head
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x).flatten(2).transpose(1, 2)     # (B, 196, dim)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed         # (B, 197, dim)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))                    # use [CLS] token

# Small config for quick tests
vit = ViT(img_size=224, patch=16, dim=192, depth=4, heads=3, mlp_dim=768, num_classes=10)
print(vit(torch.randn(2, 3, 224, 224)).shape)                   # torch.Size([2, 10])

# Pretrained ViT-B/16:
# from torchvision.models import vit_b_16, ViT_B_16_Weights
# model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
```

---

## 9. Quick Comparison

| Model | Depth | Params (approx.) | Key innovation | Best used for |
|-------|-------|------------------|----------------|---------------|
| LeNet-5 | 5 | 60K | First practical CNN | Learning, small digit tasks |
| AlexNet | 8 | 60M | ReLU, Dropout, GPU training | Historical baseline |
| VGG-16 | 16 | 138M | Uniform 3x3 stacks | Feature extraction, style transfer |
| VGG-19 | 19 | 144M | Deeper VGG | Same as VGG-16 |
| GoogLeNet | 22 | 6.8M | Inception module, 1x1 bottleneck | Accuracy under a compute budget |
| ResNet-50 | 50 | 25.6M | Residual connections | Default backbone for most vision tasks |
| MobileNetV2 | 53 | 3.4M | Depthwise separable, inverted residual | Mobile and edge deployment |
| U-Net | about 23 conv | about 31M (base 64) | Encoder-decoder + concat skips | Segmentation, diffusion backbones |
| ViT-B/16 | 12 blocks | 86M | Patches + self-attention | Large-scale pretraining, multimodal models |

## 10. Key Takeaways

1. **Depth helped, until it did not:** VGG showed depth matters; ResNet's skip connections made *very* deep networks trainable.
2. **Efficiency tricks:** 1x1 convs (GoogLeNet), depthwise separable convs (MobileNet), and global average pooling all cut parameters massively.
3. **Skip connections come in two flavors:** *addition* (ResNet) for gradient flow and *concatenation* (U-Net) for preserving spatial detail.
4. **Task decides architecture:** classification -> ResNet/ViT; mobile -> MobileNet; pixel-level output -> U-Net.
5. **Transformers vs CNNs:** ViT trades CNN inductive bias for scalability. With enough data and pretraining it matches or beats CNNs.
6. **Practical tip:** for real projects, start from **pretrained weights** (`torchvision.models` or `timm`) and fine-tune rather than training from scratch.
