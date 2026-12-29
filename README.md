<!-- Animated Hero Banner -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:d64545,50:7c3aed,100:2563eb&height=210&section=header&text=CIFAR-10%20Image%20Classifier&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Deep%20Learning%20PR%203%20%E2%80%A2%20Project%20A%20%E2%80%94%20CNN%20from%20Scratch%20%2B%20MobileNetV2&descAlignY=60&descSize=18" width="100%" alt="CIFAR-10 Image Classifier Banner"/>
</p>

<!-- Animated Typing Subtitle -->
<p align="center">
  <a href="https://cifar-10-image-classifier-by-trivedi-man.streamlit.app/">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=900&color=38BDF8&center=true&vCenter=true&width=760&lines=Project+A+%E2%80%94+CNN+from+Scratch+(CIFAR-10);LeNet-5+%E2%86%92+Custom+CNN+%E2%86%92+Data+Aug+%E2%86%92+MobileNetV2+FT;Best+Test+Accuracy%3A+86.68%25+%F0%9F%9A%80;Interactive+Real-World+vs+32%C3%9732+Streamlit+App+Live!" alt="Animated Subtitle" />
  </a>
</p>

<!-- Project Declaration & Live Badges -->
<p align="center">
  <a href="https://cifar-10-image-classifier-by-trivedi-man.streamlit.app/">
    <img src="https://img.shields.io/badge/LIVE%20APP-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit App"/>
  </a>
  <img src="https://img.shields.io/badge/Project%20Choice-Project%20A%20(CNN)-D64545?style=for-the-badge" alt="Project A"/>
  <img src="https://img.shields.io/badge/Best%20Accuracy-86.68%25-16A34A?style=for-the-badge" alt="86.68% Accuracy"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x%20%7C%20Keras%203-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
</p>

---

> ### 📌 Project Declaration
> **Selected Project:** **Project A — CNN from Scratch (CIFAR-10 Image Classifier)**  
> **Institution / Course:** Red & White Skill Education — Deep Learning (PR 3)  
> **Author:** Man Trivedi  
> **Live Interactive Demo:** 👉 **[cifar-10-image-classifier-by-trivedi-man.streamlit.app](https://cifar-10-image-classifier-by-trivedi-man.streamlit.app/)**

---

## 🚀 Live Web App — Real-World vs 32×32 Tester

Try the deployed Streamlit app directly in your browser without installing anything:

<p align="center">
  <a href="https://cifar-10-image-classifier-by-trivedi-man.streamlit.app/">
    <img src="https://img.shields.io/badge/%E2%96%B6%20Launch%20Live%20Tester-cifar--10--image--classifier--by--trivedi--man.streamlit.app-2563EB?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Live Demo"/>
  </a>
</p>

**What the interactive app lets you do:**
- **3 input modes:** Upload any JPG/PNG/WebP photo, snap a live webcam photo, or browse random **CIFAR-10 test samples** filtered by class.
- **Side-by-side resolution view:** See your **Original** photo next to the exact pixelated **`32×32` Custom CNN view** and **`96×96` MobileNetV2 view** (9× more pixels).
- **3-way prediction duel:** Compare **Custom CNN (`32×32`)**, **MobileNetV2 FT (`96×96`)**, and **MobileNetV2 FT (`32→96` degraded)** to isolate how much accuracy comes from **transfer learning** vs **higher resolution**.
- **Automatic insight banner & full 10-class comparison:** Detects high/low confidence, out-of-distribution photos, and displays interactive Top-K + 10-class Altair probability charts and saved evaluation plots.
- **Smart preprocessing guard:** Automatically detects the `mobilenet_rescale` (`Rescaling(2.0, -1.0)`) layer inside `model_mobilenetv2_ft.h5` so `[0, 1]` inputs are never double-rescaled, plus optional square center-cropping and EXIF auto-rotation for phone photos.

---

## 📊 Complete 6-Model Results Comparison

All models were trained and evaluated on the **CIFAR-10** test set (`10,000` images, `1,000` per class):

| Model | Architecture | Augmentation | Transfer Learning | Test Accuracy | Parameters |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **LeNet-5** *(Task A3.3)* | `tanh` + AvgPool + 5×5 filters | None | None | `53.37%` | `62,006` |
| **Custom CNN Baseline** *(Task A4)* | VGG-style stacked 3×3 + GAP | None | None | `78.19%` | `175,018` |
| **Custom CNN + Aug** *(Task A5.3)* | VGG-style stacked 3×3 + GAP | `ImageDataGenerator` | None | `84.92%` | `175,018` |
| **Custom CNN + Keras Aug** *(Task A5.4)* | VGG-style stacked 3×3 + GAP | Keras Prep Layers | None | `78.63%` | `175,018` |
| **MobileNetV2 Feature Ext** *(Task A6.3)* | MobileNetV2 + `Dense(128)` | None | Feature Extraction (frozen) | `85.47%` | `2,423,242` *(165,258 trainable)* |
| **🏆 MobileNetV2 Fine-Tuned** *(Task A6.4)* | MobileNetV2 (top 30 layers FT) | None | Fine-Tuning (`lr=1e-5`) | **`86.68%`** | `2,423,242` *(1,691,658 trainable)* |

### Visual Accuracy Progression

```text
LeNet-5 (53.37%)                  ██████████▋
Custom CNN — No Aug (78.19%)      ███████████████▋
Custom CNN + Keras Aug (78.63%)   ███████████████▊
Custom CNN + ImageDataGen (84.92%)█████████████████
MobileNetV2 Feature Ext (85.47%)  █████████████████▏
MobileNetV2 Fine-Tuned (86.68%)   █████████████████▍  🏆
```

> **Key Takeaways:**
> - **Stacking two `3×3` conv layers** + `ReLU` + `MaxPooling` + `GAP` jumped accuracy by **`+24.82 pp`** over LeNet-5 (`53.37% → 78.19%`).
> - **`ImageDataGenerator` augmentation** (`±15°` rotation, shifts, zoom, horizontal flip) delivered a massive **`+6.73 pp`** boost (`78.19% → 84.92%`) with **zero extra parameters**.
> - **Keras `RandomRotation(0.1)`** corresponds to `±36°` (much stronger than `±15°`), which explains its lower score (`78.63%`) compared to the milder `ImageDataGenerator` settings.
> - **MobileNetV2 Transfer Learning** pushed accuracy further to **`85.47%`** (frozen feature extraction) and **`86.68%`** after unfreezing and fine-tuning the top 30 layers at `lr=1e-5`.

---

## 🧩 Dataset — CIFAR-10

- **Source:** Built into TensorFlow (`tensorflow.keras.datasets.cifar10`) — Canadian Institute For Advanced Research.
- **Size:** `60,000` colour RGB images (`32×32×3`) — `50,000` training (`5,000`/class) & `10,000` test (`1,000`/class).
- **Classes (10):** `0: Airplane` · `1: Automobile` · `2: Bird` · `3: Cat` · `4: Deer` · `5: Dog` · `6: Frog` · `7: Horse` · `8: Ship` · `9: Truck`.
- **Preprocessing:** Normalised `uint8 [0–255]` → `float32 [0–1]`, one-hot encoded labels `(50000, 10)` for `categorical_crossentropy`.

---

## 🔬 Pipeline Overview

```mermaid
flowchart LR
    A["CIFAR-10 Dataset<br/>50K Train / 10K Test<br/>(32×32×3 RGB)"] --> B["A1: EDA & Preprocessing<br/>Normalise [0,1] + One-Hot"]
    B --> C["A2: Conv Operations<br/>SciPy Kernel • VALID/SAME<br/>Strides • 16 Feature Maps"]
    C --> D["A3: Pooling & Models<br/>Max vs Avg • Flatten<br/>LeNet-5 & Custom CNN"]
    D --> E["A4: Backprop & Training<br/>EarlyStopping + ReduceLR<br/>Confusion Matrix & Errors"]
    E --> F["A5: Data Augmentation<br/>ImageDataGenerator<br/>Keras Prep Layers"]
    F --> G["A6: Transfer Learning<br/>MobileNetV2 FE + Fine-Tune<br/>ResNet Skip Block"]
    G --> H["Streamlit Web App<br/>Real-World vs 32×32 Tester"]
```

---

## 📚 All 6 Deep Learning Topics Covered

<details open>
<summary><b>1. CNN vs ANN & Data Preprocessing (Task A1)</b></summary>

- Verified shapes `(50000, 32, 32, 3)` and `(10000, 32, 32, 3)`, `uint8` dtype, and class labels `0–9`.
- Explained why MLPs destroy 2D spatial relationships by flattening immediately, while CNNs use **sliding learnable filters** for **translation invariance** and **weight sharing** (a `3×3` filter shares `9` weights across `30×30` positions vs `1,024` independent MLP weights per neuron).
- Documented why normalising to `[0, 1]` stabilises gradients and why `softmax` + `categorical_crossentropy` expects one-hot labels.
</details>

<details>
<summary><b>2. Manual Convolution, Padding & Strides (Task A2)</b></summary>

- Applied a manual `3×3` edge-detection kernel `[[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]` via `scipy.signal.convolve2d` (`32×32 → 30×30`).
- Verified output shapes & formula $\lfloor (W - K + 2P) / S \rfloor + 1$:
  - `padding='valid'`: `stride=1 → (1, 30, 30, 8)` · `stride=2 → (1, 15, 15, 8)`
  - `padding='same'`: `stride=1 → (1, 32, 32, 8)` · `stride=2 → (1, 16, 16, 8)`
- Visualised zero-padding (`np.pad`) and **16 learned-layer feature maps** in a `4×4` grid.
</details>

<details>
<summary><b>3. Pooling, Flatten, LeNet-5 & Custom CNN (Task A3)</b></summary>

- Compared `MaxPooling2D(2,2)` vs `AveragePooling2D(2,2)` (`32×32 → 16×16`) and explained `GlobalAveragePooling2D` + `Flatten` (`(16,16,16) → (4096,)`).
- Implemented **LeNet-5 (LeCun et al., 1998)** adapted for CIFAR-10 and **manually verified every layer's parameter count**:
  - `c1_conv`: `456` · `c3_conv`: `2,416` · `c5_dense`: `48,120` · `f6_dense`: `10,164` · `output`: `850` → **Total: `62,006` ✓**
- Built a modern **VGG-style custom CNN** (`< 2M` params: **`175,018`**) with stacked `3×3` convs before pooling and `GAP`.
</details>

<details>
<summary><b>4. Backpropagation in CNN & Error Analysis (Task A4)</b></summary>

- Detailed Markdown covering the forward pass, Dense & Conv weight gradients (cross-correlation with local patches), **MaxPooling max-location switch**, **AveragePooling equal gradient split**, and **Flatten reshape**.
- Trained with `EarlyStopping(patience=10, restore_best_weights=True)` (stopped at **epoch 25**) and `ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)`.
- **Top 3 Most-Confused Pairs** (Custom CNN, No Aug — due to low `32×32` resolution):
  1. **Cat ↔ Dog:** `294` errors (`Cat→Dog: 119`, `Dog→Cat: 175`)
  2. **Automobile ↔ Truck:** `120` errors (`Auto→Truck: 80`, `Truck→Auto: 40`)
  3. **Airplane ↔ Bird:** `119` errors (`Airplane→Bird: 74`, `Bird→Airplane: 45`)
</details>

<details>
<summary><b>5. Data Augmentation (Task A5)</b></summary>

- Reduced overfitting via synthetic dataset expansion using both **`ImageDataGenerator`** (`84.92%` test accuracy) and modern **Keras preprocessing layers** (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomTranslation` — `78.63%`).
- Visualised `1 original + 9 augmented` transformations in a `2×5` grid and plotted the 4-line train/val comparison.
</details>

<details>
<summary><b>6. Transfer Learning & Residual Connection (Task A6)</b></summary>

- Resized CIFAR-10 inputs to `96×96` via a memory-safe `tf.data` pipeline with internal `Rescaling(scale=2.0, offset=-1.0)` matching ImageNet `MobileNetV2`.
- **Stage 1 — Feature Extraction:** Froze backbone (`165,258` trainable / `2,257,984` frozen), trained 20 epochs (`lr=1e-3`) → **`85.47%`**.
- **Stage 2 — Fine-Tuning:** Unfroze top 30 layers (`1,691,658` trainable / `731,584` frozen), trained 10 epochs (`lr=1e-5`) → **`86.68%`**.
- Built a **non-linear ResNet-style residual block** in the Keras Functional API (`1×1` shortcut + two `3×3` convs → `Add` → `ReLU`) demonstrating how skip connections solve vanishing gradients.
</details>

---

## 🖼️ Plots & Visualisations

<table>
  <tr>
    <td align="center" width="50%">
      <img src="plots/a1_sample_grid.png" alt="CIFAR-10 5x10 Sample Grid" width="100%"/><br/>
      <sub><b>Task A1.2:</b> CIFAR-10 — 5 Samples per Class (5×10 Grid)</sub>
    </td>
    <td align="center" width="50%">
      <img src="plots/a1_pixel_histograms.png" alt="Pixel Histograms Before and After Normalisation" width="100%"/><br/>
      <sub><b>Task A1.3:</b> Pixel Distribution Before (0–255) & After (0–1)</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="plots/a2_manual_convolution.png" alt="Manual 2D Convolution" width="100%"/><br/>
      <sub><b>Task A2.1:</b> Manual 3×3 Edge Kernel via SciPy</sub>
    </td>
    <td align="center">
      <img src="plots/a2_zero_padding.png" alt="Zero Padding" width="100%"/><br/>
      <sub><b>Task A2.2:</b> Border Zero-Padding for SAME Convolution</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="plots/a2_feature_maps_16.png" alt="16 Feature Maps" width="100%"/><br/>
      <sub><b>Task A2.4:</b> 16 Feature Maps from Single Conv2D Layer</sub>
    </td>
    <td align="center">
      <img src="plots/a3_maxpool_16.png" alt="MaxPooling Feature Maps" width="100%"/><br/>
      <sub><b>Task A3.1:</b> After MaxPooling2D(2,2) — Halved to 16×16</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="plots/a3_avgpool_16.png" alt="AveragePooling Feature Maps" width="100%"/><br/>
      <sub><b>Task A3.1:</b> After AveragePooling2D(2,2) — Smoother 16×16</sub>
    </td>
    <td align="center">
      <img src="plots/a4_cnn_training_curves.png" alt="Custom CNN Training Curves" width="100%"/><br/>
      <sub><b>Task A4.3:</b> Custom CNN Curves (EarlyStopping + LR Drops)</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="plots/a4_confusion_matrix.png" alt="Confusion Matrix" width="100%"/><br/>
      <sub><b>Task A4.4:</b> 10×10 Confusion Matrix (Custom CNN)</sub>
    </td>
    <td align="center">
      <img src="plots/a4_misclassified.png" alt="10 Misclassified Images" width="100%"/><br/>
      <sub><b>Task A4.4:</b> 10 Misclassified CIFAR-10 Test Samples</sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="plots/a5_augmentation_grid.png" alt="Data Augmentation Grid" width="100%"/><br/>
      <sub><b>Task A5.2:</b> Original + 9 Random Augmented Transforms</sub>
    </td>
    <td align="center">
      <img src="plots/a5_aug_comparison.png" alt="Augmentation Comparison" width="100%"/><br/>
      <sub><b>Task A5.3:</b> Baseline vs ImageDataGenerator (4-Line Plot)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="plots/a6_transfer_learning_curves.png" alt="MobileNetV2 Transfer Learning Curves" width="75%"/><br/>
      <sub><b>Task A6.4:</b> MobileNetV2 Feature Extraction (20 ep) → Fine-Tuning Top 30 Layers (10 ep, lr=1e-5)</sub>
    </td>
  </tr>
</table>

---

## 🗂️ Repository Structure

```text
CIFAR-10 Image Classifier/
├── app.py                           # Streamlit Real-World vs 32×32 Tester web app
├── requirements.txt                 # Dependencies (includes numpy<2.6 fix for TF Cloud)
├── README.md                        # Project documentation
├── Models/
│   ├── model_cnn_cifar10.h5         # Custom VGG-style CNN (175,018 params | 78.19%)
│   └── model_mobilenetv2_ft.h5      # Fine-tuned MobileNetV2 (2,423,242 params | 86.68%)
├── Notebook/
│   └── Image Classifier.ipynb       # Complete Tasks A1–A6 notebook
└── plots/                           # All 13 saved visualisations & curves
```

---

## ⚙️ Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
cd <YOUR_REPO_NAME>

# 2. Create & activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the interactive Streamlit app
streamlit run app.py
```

To explore or re-run the training notebook:

```bash
jupyter notebook "Notebook/Image Classifier.ipynb"
```

> **Note on `numpy<2.6`:** On Streamlit Community Cloud, NumPy `2.6+` makes `np.issubdtype` a read-only built-in, which breaks `import tensorflow` inside `tf_export.py`. Pinning `numpy<2.6` in `requirements.txt` resolves it cleanly.

---

## 🎥 Video Explanation

> Recorded **5–10 minute** walkthrough (face PiP + screen) covering all 6 task groups, the 7 required concepts (CNN vs ANN, VALID/SAME formula, MaxPooling max-location switch, LeNet-5 history, data augmentation, FE vs FT, and residual skip connections), plus a live demo of the deployed Streamlit app.

- **Video Link:** `[Watch Explanation Video (Google Drive / YouTube Unlisted)](<PASTE_YOUR_VIDEO_LINK_HERE>)`

---

## 🛠️ Tools & Technologies

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy"/>
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Altair-4B8BBE?style=flat-square" alt="Altair"/>
  <img src="https://img.shields.io/badge/Pillow-3776AB?style=flat-square" alt="Pillow"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter"/>
</p>

---

<!-- Animated Footer Wave -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:2563eb,50:7c3aed,100:d64545&height=110&section=footer" width="100%" alt="Footer Wave"/>
</p>
