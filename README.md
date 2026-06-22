深度学习YOLOV11模型如何训练双模态RGB和IR无人机检测数据集的训练 可见光与红外无人机检测数据集
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/da4dc08ada9e47bcaeb45fa94c0d0a2c.jpeg)

---

### **可见光与红外无人机检测数据集（YOLO格式）**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 可见光（RGB）与红外（IR）无人机检测数据集 |
| **来源** | 开源数据集 Anti-UAV300 |
| **数据处理方式** | 视频每20帧抽取1帧（20抽帧） |
| **模态类型** | 可见光（RGB）和红外（IR），图像一一对应 |
| **标注格式** | 已转换为 YOLO 格式（`.txt` 标签文件） |
| **适用模型** | YOLO 系列（已验证支持 YOLOv11n） |
| **使用说明** | 可直接用于训练，无需格式转换 |

---

### **数据集划分统计表**

| 数据集类型 | 可见光（RGB）图像数量 | 红外（IR）图像数量 |
|------------|------------------------|---------------------|
| **训练集（Train）** | 5,104 张 | 5,104 张 |
| **验证集（Val）** | 2,209 张 | 2,209 张 |
| **测试集（Test）** | 2,203 张 | 2,203 张 |
| **总计** | 9,516 张 | 9,516 张 |

---

### **YOLOv11n 模型训练性能对比**

| 模态 | mAP@50-95 | 备注 |
|------|-----------|------|
| **可见光（RGB）** | **0.713** | 检测精度较高，纹理细节丰富 |
| **红外（IR）** | **0.657** | 适用于夜间或低光环境，鲁棒性强 |

---

> ✅ **双模态配对数据**：RGB 与 IR 图像严格对应，适用于多模态融合检测研究。  
> 🚀 ****：已转为 YOLO 格式，支持端到端训练。  
> 🌙 **红外优势**：在夜间、雾霾、低光照等复杂环境下表现稳定。  
> 📊 **性能差异**：可见光在清晰条件下精度更高（mAP 0.713），红外稍低但更具全天候能力。
> ![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c2ca26895e174ffab51b34ed0ecb9afe.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5f4e814345524bd68250d8edbb5cb25d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1f19bc8c0cfa412ca37003a10e920c34.png)

---



---

我们以 **YOLOv11n（nano 版本）** 为例，来训练你的 **多模态无人机检测数据集（RGB + IR）**。

---

# ✅ 任务目标：训练一个能同时/融合处理 **可见光（RGB）与红外（IR）图像** 的无人机检测模型

数据来源：**Anti-UAV300** 数据集（已抽帧 + 转为 YOLO 格式）  
数据规模：
- 训练集：5104 张 RGB + 5104 张 IR（配对）
- 验证集：2209 张 RGB + 2209 张 IR
- 测试集：2203 张 RGB + 2203 张 IR

---

## 🎯 挑战与解决方案

| 挑战 | 解决方案 |
|------|----------|
| 多模态输入（RGB + IR） | 使用 **双分支网络（Two-Stream Network）** 或 **通道拼接（Concatenate）** |
| 模型不原生支持双输入 | 需 **自定义模型结构**（修改 YOLOv10 的 Backbone） |
| 数据配对 | 保证 RGB 与 IR 图像按帧对齐，标签一致 |

---

由于 **Ultralytics YOLO 默认不支持双模态输入**，我们需要 **自定义训练流程**。以下是 **完整可行的训练方案**。

---

## ✅ 一、环境准备

```bash
# 创建环境
conda create -n anti-uav python=3.9
conda activate anti-uav

# 安装 PyTorch（CUDA 11.8）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 YOLOv10
pip install ultralytics

# 其他依赖
pip install opencv-python numpy matplotlib pillow
```

验证：
```python
import torch
print(torch.cuda.is_available())  # True
```

---

## ✅ 二、数据集结构

```
datasets/anti-uav/
├── rgb/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
├── ir/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── data_rgb.yaml
```

> ✅ 注意：RGB 与 IR 的 `labels` 完全一致（同一帧，同一目标）

---

## ✅ 三、训练策略选择

### 方案 A：**单模态分别训练**（简单，推荐初试）

分别训练两个模型：
- `model_rgb = YOLO('yolov10n.pt')` → 训练 RGB
- `model_ir  = YOLO('yolov10n.pt')` → 训练 IR

```python
# train_rgb.py
from ultralytics import YOLO
model = YOLO('yolov10n.pt')
model.train(
    data='data_rgb.yaml',
    epochs=200,
    imgsz=640,
    batch=32,
    name='anti_uav_rgb',
    device='cuda',
    amp=True,
    close_mosaic=15,
    optimizer='AdamW'
)
```

优点：简单、稳定  
缺点：无法融合双模态优势

---

### 方案 B：**通道拼接法（Concatenate RGB + IR）** ✅ 推荐

将 RGB (3通道) 与 IR (1通道灰度) 拼接为 **4通道输入**，修改 YOLOv10 的第一层卷积以支持 4 输入通道。

#### 步骤 1：预处理图像（拼接）

```python
# preprocess.py
import cv2
import os
import numpy as np

def merge_rgb_ir(rgb_path, ir_path, output_path):
    rgb = cv2.imread(rgb_path)  # 512x512x3
    ir = cv2.imread(ir_path, 0)  # 512x512 (灰度)
    ir = np.expand_dims(ir, axis=2)  # 512x512x1

    # 归一化到 [0,1] 再拼接
    rgb = rgb.astype(np.float32) / 255.0
    ir = ir.astype(np.float32) / 255.0

    fused = np.concatenate([rgb, ir], axis=2)  # 512x512x4
    np.save(output_path, fused)  # 保存为 .npy

# 示例：遍历所有图像对
rgb_train_dir = "datasets/anti-uav/rgb/images/train"
ir_train_dir = "datasets/anti-uav/ir/images/train"
out_dir = "datasets/anti-uav/fused/train"

os.makedirs(out_dir, exist_ok=True)

for img_name in os.listdir(rgb_train_dir):
    rgb_path = f"{rgb_train_dir}/{img_name}"
    ir_path = f"{ir_train_dir}/{img_name}"
    out_path = f"{out_dir}/{img_name.replace('.jpg', '.npy')}"
    if os.path.exists(ir_path):
        merge_rgb_ir(rgb_path, ir_path, out_path)
```

#### 步骤 2：修改 YOLOv10 模型输入通道

⚠️ 需要 **修改源码** 或使用 **自定义模型**

```python
# custom_model.py
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import Conv
import torch.nn as nn
import torch

# 自定义 4通道 Conv Stem
class Conv4d(Conv):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__(c1, c2, k, s, p, g, d, act)
        self.conv = nn.Conv2d(4, c2, k, s, autopad(k, p), groups=g, dilation=d, bias=False)

# 修改 YOLOv10n 的第一层
def create_fused_yolov10():
    model = YOLO('yolov10n.pt')
    ckpt = model.model  # 加载权重

    # 修改第一层卷积：3 -> 4 通道
    old_conv = ckpt.model[0]
    new_conv = Conv(4, 16, 3, 2)  # 假设输入 4 通道

    # 复制原有权重，新通道初始化为 IR 通道（可复制 R 通道或零初始化）
    with torch.no_grad():
        new_conv.conv.weight[:, :3] = old_conv.conv.weight  # 前3通道复制 RGB
        new_conv.conv.weight[:, 3:] = old_conv.conv.weight.mean(dim=1, keepdim=True)  # IR 初始化为平均

    ckpt.model[0] = new_conv

    return model
```

#### 步骤 3：自定义数据加载器（读取 .npy）

```python
# custom_dataset.py
from torch.utils.data import Dataset
import numpy as np

class FusedDataset(Dataset):
    def __init__(self, npy_dir, label_dir, imgsz=640, augment=True):
        self.npy_files = [f for f in os.listdir(npy_dir) if f.endswith('.npy')]
        self.npy_dir = npy_dir
        self.label_dir = label_dir
        self.imgsz = imgsz
        self.augment = augment

    def __len__(self):
        return len(self.npy_files)

    def __getitem__(self, idx):
        npy_path = os.path.join(self.npy_dir, self.npy_files[idx])
        image = np.load(npy_path)  # 512x512x4
        image = np.transpose(image, (2, 0, 1))  # 4x512x512

        # 读取标签（YOLO 格式）
        txt_file = self.npy_files[idx].replace('.npy', '.txt')
        label_path = os.path.join(self.label_dir, txt_file)
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    labels.append(list(map(float, line.strip().split())))
        labels = torch.tensor(labels) if labels else torch.zeros((0, 5))

        return torch.from_numpy(image), labels
```

> ⚠️ 此方案需深入集成到 YOLO 训练流程，适合有开发能力的团队。

---

### 方案 C：**双分支特征融合（Two-Stream Fusion）**（高级）

- 分别用两个 YOLO 提取 RGB 和 IR 特征
- 在 Neck 层（如 PAN）进行特征图融合
- 需完全自定义模型架构

👉 适合科研或高精度场景，实现复杂。

---

## ✅ 四、推荐简化方案：**后期融合（Late Fusion）**

### 思路：
1. 分别训练 **RGB 模型** 和 **IR 模型**
2. 推理时：
   - 两模型分别预测
   - 合并检测框（NMS 融合）
   - 置信度加权平均

```python
# late_fusion.py
from ultralytics import YOLO
import torch

model_rgb = YOLO('runs/anti_uav_rgb/weights/best.pt')
model_ir = YOLO('runs/anti_uav_ir/weights/best.pt')

def late_fusion_predict(img_rgb, img_ir, conf_thres=0.25):
    # 分别推理
    results_rgb = model_rgb(img_rgb, conf=conf_thres, verbose=False)
    results_ir = model_ir(img_ir, conf=conf_thres, verbose=False)

    # 获取预测框
    boxes_rgb = results_rgb[0].boxes
    boxes_ir = results_ir[0].boxes

    # 合并所有框（可加权：IR 夜间更强，RGB 白天更强）
    all_boxes = torch.cat([boxes_rgb.data, boxes_ir.data], dim=0)

    # 全局 NMS
    keep = torch.ops.torchvision.nms(all_boxes[:, :4], all_boxes[:, 4], iou_threshold=0.5)
    fused_boxes = all_boxes[keep]

    return fused_boxes
```

✅ 优点：简单、有效、无需修改模型  
✅ 推荐用于实际项目

---

## ✅ 五、评估代码

```python
# evaluate.py
from ultralytics import YOLO

# 评估 RGB 模型
model_rgb = YOLO('runs/anti_uav_rgb/weights/best.pt')
metrics_rgb = model_rgb.val(data='data_rgb.yaml', split='val')

print(f"RGB mAP@0.5: {metrics_rgb.box.map:.4f}")

# 评估 IR 模型
model_ir = YOLO('runs/anti_uav_ir/weights/best.pt')
metrics_ir = model_ir.val(data='data_ir.yaml', split='val')

print(f"IR mAP@0.5: {metrics_ir.box.map:.4f}")
```

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/44156c968630441bab2913dd9d0176f1.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/185b00e170a54ac4b32f709b46cad19e.png)

可见光RGB训练结果
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a78f2f23f9484bf083ef18578c82f6f5.png)
红外无人机训练IR训练结果

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/177fbe5c654d4a0ca25b82ad9769b097.png)
