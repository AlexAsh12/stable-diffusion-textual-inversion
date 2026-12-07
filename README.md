<div align="center">

# Diffusion Model Personalization via Textual Inversion

**Teaching Stable Diffusion a new visual concept from five photos, by training a single word embedding.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Diffusers](https://img.shields.io/badge/Hugging%20Face-Diffusers-FFD21E?logo=huggingface&logoColor=black)
![Stable Diffusion](https://img.shields.io/badge/Stable%20Diffusion-v1.5-6E44FF)
![Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)

[Overview](#overview) · [Results](#results) · [Method](#method) · [Analysis](#analysis) · [Reproduce](#reproducing-the-experiments) · [Report](AI_Textual_Inversion_Report.pdf)

<br>

<img src="Capture_Textual_Inversion_cat.PNG" width="900" alt="Reverse diffusion: a Russian Blue cat emerging from noise on a cobblestone street">

<sub>Reverse diffusion for the prompt <code>"a photo of a &lt;cat2&gt; on a cobblestone street"</code>, from pure noise to the final image.</sub>

</div>

---

## Overview

[Textual Inversion](https://arxiv.org/abs/2208.01618) personalizes a pretrained text-to-image model **without touching its weights**.
A new placeholder token, `<cat2>`, is added to the CLIP tokenizer, and only its embedding vector (768 values) is optimized so that Stable Diffusion learns to associate it with a specific cat.
Once trained, `<cat2>` can be used in any prompt like an ordinary word.

| | |
|---|---|
| **Base model** | `stable-diffusion-v1-5` (VAE, U-Net and CLIP text encoder all frozen) |
| **Trainable parameters** | 1 embedding vector, 768 values, well under 0.01 % of the model |
| **Training data** | 5 photos of a Russian Blue cat |
| **Evaluation** | CLIP-I (image fidelity) and CLIP-T (prompt alignment) with `clip-vit-base-patch32` |

*Assignment 3 of CSE4007 Artificial Intelligence, Hanyang University (Seoul), May 2026.*

## Results

### Before and after training

<p align="center">
  <img src="assets/reference_images.jpg" width="900" alt="The five reference photos of the Russian Blue cat"><br>
  <sub><b>Input:</b> the five reference photos used for training.</sub>
</p>

<p align="center">
  <img src="assets/generated_cat2.jpg" width="900" alt="Five images generated with the learned token"><br>
  <sub><b>Output:</b> images generated with the learned <code>&lt;cat2&gt;</code> token. Grey coat, yellow-green eyes and body shape are preserved.</sub>
</p>

### New contexts

The learned token is combined with prompts that never appear in the training data (1 000 training steps):

<table>
  <tr>
    <td align="center"><img src="assets/prompt_cobblestone.jpg" width="200"><br><sub>"a photo of a &lt;cat2&gt;<br>on a cobblestone street"</sub></td>
    <td align="center"><img src="assets/prompt_gallery.jpg" width="200"><br><sub>"a photo of a &lt;cat2&gt;<br>in a modern gallery"</sub></td>
    <td align="center"><img src="assets/prompt_painting.jpg" width="200"><br><sub>"a painting of a #lt;cat2#gt;"</sub><br><br></td>
    <td align="center"><img src="assets/prompt_snow.jpg" width="200"><br><sub>"a photo of a &lt;cat2&gt;<br>in the snow"</sub></td>
  </tr>
  <tr>
    <td align="center">CLIP-I <b>0.820</b><br>CLIP-T <b>0.318</b></td>
    <td align="center">CLIP-I <b>0.919</b><br>CLIP-T <b>0.256</b></td>
    <td align="center">CLIP-I <b>0.868</b><br>CLIP-T <b>0.226</b></td>
    <td align="center">CLIP-I <b>0.849</b><br>CLIP-T <b>0.236</b></td>
  </tr>
</table>

| Metric | Measures | Average |
|---|---|---:|
| **CLIP-I** | Cosine similarity between generated and reference image | **0.864** |
| **CLIP-T** | Cosine similarity between generated image and prompt | **0.259** |

Identity is preserved very well (high CLIP-I), while prompt alignment is weaker.
The clearest example is the snow prompt: the model kept an indoor wooden floor, a background shared by the reference photos, instead of generating snow.

## Method

```mermaid
flowchart LR
    A["Reference images"] --> B["VAE encoder<br>(frozen)"]
    B --> C["Latent z"]
    C --> D["Add noise at<br>random timestep t"]
    P["'a photo of a #lt;cat2#gt;'"] --> T["CLIP text encoder<br>(frozen, except #lt;cat2#gt;)"]
    D --> U["U-Net<br>(frozen)"]
    T --> U
    U --> L["MSE between predicted<br>and true noise"]
    L -. "gradient on the<br>#lt;cat2#gt; embedding only" .-> T
```

1. **Tokenizer**: add `<cat2>` to the CLIP tokenizer and initialize its embedding with the embedding of `cat`.
2. **Freezing**: freeze the VAE, the U-Net and the text encoder. After each backward pass, gradients of every token except `<cat2>` are zeroed.
3. **Forward diffusion**: encode a reference image into latent space with the VAE and add Gaussian noise at a random timestep.
4. **Noise prediction**: the U-Net predicts the noise, conditioned on a prompt template containing `<cat2>` (e.g. *"a close-up photo of a `<cat2>`"*).
5. **Loss**: minimize the latent diffusion objective

$$\mathcal{L} = \mathbb{E}_{z,\epsilon,t}\Big[\big\lVert \epsilon - \epsilon_\theta\big(z_t,\, t,\, \tau_\theta(P)\big)\big\rVert^2\Big]$$

where $z_t$ is the noisy latent, $\epsilon$ the true noise, $\epsilon_\theta$ the U-Net and $\tau_\theta(P)$ the text embedding of the prompt.

### Training configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW, on the input embeddings only |
| Learning rate | 5 × 10⁻⁴, scaled by batch size |
| Batch size | 4 |
| Training steps | 1 000 |
| Precision | fp16 for U-Net and VAE, fp32 for the text encoder, with `torch.autocast` |
| Memory | Gradient checkpointing |
| Seed | 42 |

## Analysis

**Strengths**
- Very cheap: one 768-dimensional vector is trained, so the learned concept is a file of a few kilobytes.
- No catastrophic forgetting: the base model is unchanged and keeps all its general knowledge.
- The token composes with arbitrary prompts and styles.

**Limitations and failure modes**

| Failure mode | Cause |
|---|---|
| Background entanglement | The embedding also captures the shared indoor background (snow prompt). |
| Identity drift | With fewer than 3 reference images, the concept is hard to separate from the initializer token. |
| Overfitting | With many steps (2 000+) and a high learning rate, outputs copy the reference images. |
| Generic outputs | A poorly chosen initializer token (e.g. `object` instead of `cat`) loses the distinctive features. |
| Limited capacity | A single vector cannot encode every fine-grained detail of a complex concept. |

**Proposed improvements** (discussed in the report, not implemented)
- **Data augmentation**: random flips, color jitter and random resized crops to diversify the reference set.
- **Multi-token representation**: learn several tokens (`<cat2_1> <cat2_2>`) for more capacity.
- **Prior-preservation loss**: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{TI}} + \lambda\,\mathcal{L}_{\text{prior}}$ to limit overfitting.
- **Cosine regularization**: $\mathcal{L}_{\text{reg}} = 1 - \cos(e_{\texttt{<cat2>}}, e_{\texttt{cat}})$ to keep the embedding close to its initializer.

## Repository structure

| File | Content |
|---|---|
| [`Assignment3_Textual_Inversion.ipynb`](Assignment3_Textual_Inversion.ipynb) | Main notebook: setup, training, generation, denoising visualization, CLIP evaluation |
| [`assignment3_textual_inversion.py`](assignment3_textual_inversion.py) | Python export of the notebook |
| [`AI_Textual_Inversion_Report.pdf`](AI_Textual_Inversion_Report.pdf) | Full report: method, experiments, figures and analysis |
| [`Capture_Textual_Inversion_cat.PNG`](Capture_Textual_Inversion_cat.PNG) | Denoising process visualization |
| [`assets/`](assets) | Images used in this README |

## Reproducing the experiments

1. Open `Assignment3_Textual_Inversion.ipynb` in Google Colab and select a **GPU runtime**.
2. Put 4 to 6 photos of your concept in a Google Drive folder and set `images_path`, `placeholder_token` and `initializer_token` in the configuration cell.
3. Run the cells in order: install dependencies, set up the tokenizer and models, train, then generate images with your token.
4. Run the last section to compute CLIP-I and CLIP-T scores.

## Reference

Gal, R., Alaluf, Y., Atzmon, Y., Patashnik, O., Bermano, A. H., Chechik, G., Cohen-Or, D. (2022).
*An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion.* [arXiv:2208.01618](https://arxiv.org/abs/2208.01618)

---

<div align="center">
<sub>Alexandre Folleas · CSE4007 Artificial Intelligence · Hanyang University · May 2026</sub>
</div>
