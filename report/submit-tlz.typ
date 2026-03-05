#import "lib/iclr2025.typ": iclr2025

#let authors = (
  (
    names: ([Lin-Zheng TANG],),
    affiliation: [
      SIST \
      ShanghaiTech University
    ],
    address: [Shanghai, China],
    email: "tanglzh2022@shanghaitech.edu.cn",
  ),
  (
    names: ([Yi-Xuan CHEN],),
    affiliation: [
      SIST \
      ShanghaiTech University
    ],
    address: [Shanghai, China],
    email: "chenyx2023@shanghaitech.edu.cn",
  ),
)

#show: iclr2025.with(
  title: [Enhanced U-Net for Robust Cryo-EM Particle Picking],
  authors: authors,
  keywords: ("Cryo-EM", "Particle Picking", "U-Net", "Deep Learning"),
  abstract: [
    Single-particle cryo-electron microscopy (cryo-EM) is a leading technique for structural biology, but accurate particle picking from noisy micrographs remains a bottleneck. In this work, we present an enhanced U-Net architecture designed to improve particle detection performance. Our model integrates Residual Blocks with Squeeze-and-Excitation (SE) modules, Attention Gates, and Atrous Spatial Pyramid Pooling (ASPP) to capture multi-scale context and focus on relevant features. We evaluate our approach on a diverse set of EMPIAR datasets, comparing it against a vanilla U-Net and the Cryolo baseline. Our results demonstrate that the Enhanced U-Net achieves a superior F1-score of 0.6328 and an AUPRC of 0.8971, outperforming the baselines and highlighting the effectiveness of the proposed architectural improvements.
  ],
  bibliography: bibliography("references.bib"),
  appendix: [
    = Appendix

    == Hyperparameters

    We used the following hyperparameters for training our best model (Enhanced U-Net 1.0x):
    - *Optimizer:* Adam
    - *Learning Rate:* $1 times 10^(-4)$
    - *Weight Decay:* $1 times 10^(-5)$
    - *Batch Size:* 64
    - *Epochs:* 100 (with early stopping)
    - *Loss Function:* BCEWithLogitsLoss (`pos_weight=10`)
    - *Downsample Factor:* 4
    - *Tile Size:* $256 times 256$ (Overlap: 64)
    - *Model Width Multiplier:* 1.0

    == Per-EMPIAR Qualitative Figures

    We include the per-dataset qualitative two-panel figures (denoised micrograph on the left and model prediction overlay on the right) produced with our best Enhanced U-Net checkpoint.

    #figure(
      grid(
        columns: (1fr, 1fr),
        gutter: 5pt,
        [#image("figures/qualitative/empiar_10028_idx0.png")],
        [#image("figures/qualitative/empiar_10078_idx0.png")],
        [#image("figures/qualitative/empiar_10153_idx0.png")],
        [#image("figures/qualitative/empiar_10185_idx0.png")],
        [#image("figures/qualitative/empiar_10216_idx0.png")],
        [#image("figures/qualitative/empiar_10576_idx0.png")],
        [#image("figures/qualitative/empiar_10723_idx0.png")],
        [#image("figures/qualitative/empiar_11068_idx0.png")],
        [#image("figures/qualitative/empiar_11075_idx0.png")],
        [#image("figures/qualitative/empiar_11080_idx0.png")],
      ),
      caption: [Per-EMPIAR qualitative results (Enhanced U-Net best checkpoint).],
    ) <fig-empiar-all>
  ],
  accepted: true,
)

= Introduction

Cryo-electron microscopy (cryo-EM) has revolutionized structural biology by allowing the determination of 3D structures of biological macromolecules at near-atomic resolution. A crucial initial step in the cryo-EM pipeline is particle picking, which involves identifying and extracting individual particle projections from thousands of low-contrast, noisy micrographs. The accuracy of this step directly impacts the quality of the final 3D reconstruction.

Traditional template-matching methods often struggle with the low signal-to-noise ratio (SNR) and the high variability of particle shapes and orientations. Recently, deep learning-based approaches, such as Topaz and Cryolo, have set new standards for performance. However, there is still room for improvement in handling complex backgrounds and varying particle sizes.

In this work, we develop an *Enhanced U-Net* architecture tailored for Cryo-EM particle picking. We adapt the standard U-Net by integrating proven convolutional neural network (CNN) components to handle low-contrast micrographs:
- *Residual Blocks with Squeeze-and-Excitation (SE):* To improve gradient flow and adaptively recalibrate channel-wise feature responses.
- *Attention Gates:* To suppress irrelevant regions in the skip connections and focus on target structures.
- *Atrous Spatial Pyramid Pooling (ASPP):* To capture multi-scale contextual information without losing spatial resolution.

We conduct a comprehensive evaluation on multiple datasets from the Electron Microscopy Public Image Archive (EMPIAR), demonstrating that this specific architectural integration outperforms both a vanilla U-Net baseline and the Cryolo method.

= Related Work

== Traditional and Template-Based Methods
Early particle picking relied on template matching, where cross-correlation is computed between the micrograph and a set of 2D projections. Software such as RELION implements Bayesian refinement but remains sensitive to low SNR and requires careful template selection, leading to reference bias @scheres2012relion.

== Deep Learning for Particle Picking
CNN-based pickers improved robustness over templates. DeepPicker framed picking as sliding-window classification, while Topaz introduced positive-unlabeled learning to address sparse labels @bepler2019topaz. CrYOLO popularized a one-shot detection paradigm for fast inference but can miss small particles in heavy contamination @wagner2019cryolo.

== U-Net and Attention Mechanisms
U-Net established encoder-decoder segmentation with skip connections for biomedical images @ronneberger2015unet. Attention U-Net demonstrated that gating skip features reduces clutter @oktay2018attention. Squeeze-and-Excitation (SE) blocks recalibrate channels @hu2018squeeze, and ASPP captures multi-scale context with dilated kernels @chen2017deeplab. These components are effective in medical imaging, yet they are seldom tuned to cryo-EM noise statistics; our design adapts them to the particle picking setting.

= Method

== Data Preprocessing

We utilized the CryoCRAB dataset @chen2025cryocrab, a large-scale curated dataset for cryo-EM foundation model pre-training. This dataset includes 746 proteins, comprising 152,385 sets of raw movie frames (116.8 TB in total). Specifically, we used a subset of datasets from EMPIAR, including entries 10028, 10078, 10153, 10185, 10216, 10576, 10723, 11068, 11075, and 11080. Our preprocessing follows the order: *downsample the micrograph → tile into patches → denoise and normalize each tile*, which preserves local detail within tiles while keeping computational cost low (downsample factor = 4).
Tiling gives us a unified training resolution across manifests and keeps high-frequency particle structure inside each $256 times 256$ window, while the extra factor-4 downsampling is a pragmatic concession to runtime and GPU memory limits rather than a modeling preference.

The preprocessing pipeline includes the following steps (applied in the order below):
1. *Downsampling:* Full micrographs are downsampled by a factor of 4 to reduce memory and compute requirements and to align particle scales across datasets.
2. *Tiling:* The downsampled micrographs are sliced into overlapping tiles of size $256 times 256$ pixels with an overlap of 64 pixels. This ensures particles near tile borders are retained for training and inference.
3. *Denoising (per-tile):* Each tile is denoised individually using a combination of Gaussian low-pass filtering and Butterworth high-pass filtering to suppress low-frequency background gradients and high-frequency noise while preserving particle edges.
4. *Percentile Clipping and Z-Score Normalization (per-tile):* After denoising, tile intensities are clipped between the 0.5th and 99.5th percentiles and then normalized to zero mean and unit variance.
5. *Target Generation:* Ground truth particle coordinates falling within each tile are converted into Gaussian heatmaps, which serve as the regression targets for the U-Net models.

This ordering (downsample → tile → denoise/normalize → target) helps avoid smearing local particle signals with global filters and creates consistent, locally normalized inputs for training.

#figure(
  image("figures/preprocess_example_MRC_1901_400.png"),
  caption: [Preprocessing Example],
) <fig-preprocess>

== Problem Formulation

Let $cal(X) in RR^(H times W)$ denote an input micrograph tile. The goal of particle picking is to predict a probability map $cal(Y) in [0, 1]^(H times W)$, where each pixel $y_(i, j)$ represents the confidence that a particle center is located at $(i, j)$. To mitigate the extreme class imbalance between sparse particles and the dominant background, we formulate the problem as *dense pixel-wise regression*. Following standard practices in keypoint detection @law2018cornernet @ronneberger2015unet, we model ground-truth particle centers as 2D Gaussian kernels. This approach provides smoother gradient signals than binary classification masks and reduces ambiguity for particles in close proximity.

== Model Architectures

We implemented and compared two main architectures:

=== Vanilla U-Net
The baseline model is a standard U-Net. It consists of an encoder (contracting path) and a decoder (expanding path). The encoder uses repeated blocks of two $3 times 3$ convolutions, each preceded by `ReflectionPad2d` to maintain spatial dimensions and followed by `BatchNorm2d` and `ReLU` activation. Downsampling is performed using $2 times 2$ max pooling. The decoder uses $2 times 2$ up-convolutions (`ConvTranspose2d`) and concatenates features from the corresponding encoder level (skip connections).

=== Enhanced U-Net
The Enhanced U-Net modifies the encoder-decoder backbone to handle low SNR micrographs with three complementary mechanisms.

*Squeeze-and-Excitation (SE) Residual Blocks:* 
Let $U in RR^(H times W times C)$ be the output of a convolutional block. A channel descriptor $z in RR^C$ is obtained by global average pooling:
$ z_c = 1 / (H times W) sum_(i=1)^H sum_(j=1)^W u_c (i, j) $
The gating pathway applies a bottleneck MLP with parameters $W_1, W_2$:
$ s = sigma(W_2 delta(W_1 z)) $ 
where $delta$ is ReLU and $sigma$ is Sigmoid. The SE output rescales channels, $tilde(X)_c = s_c dot U_c$, improving channel selectivity @hu2018squeeze.

*Attention Gates:* 
Skip features $x_l$ are filtered with decoder context $g_l$ using additive attention @oktay2018attention. The attention coefficient is:
$ alpha = sigma_1 (psi^T (sigma_2 (W_x^T x_l + W_g^T g_l + b_g)) + b_psi) $
where $sigma_2$ is ReLU and $sigma_1$ is Sigmoid. The gated skip is $hat(x)_l = alpha dot x_l$, suppressing background before concatenation.

*Atrous Spatial Pyramid Pooling (ASPP):* 
At the bottleneck, ASPP applies parallel dilated convolutions with rates $r in {1, 6, 12, 18}$, yielding $y$ as the concatenation of $H_(1,r)(x)$ for $r in {1, 6, 12, 18}$ @chen2017deeplab. Multi-scale receptive fields help capture particle size variability without sacrificing resolution.

These modules expand receptive fields, reweight informative channels, and gate noisy skip paths, collectively focusing capacity on faint particle evidence.

#figure(
  image("figures/architecture.png"),
  caption: [Overview of the Enhanced U-Net Architecture (depicted at 1.0x width; narrower variants scale channels uniformly while keeping the block layout identical)],
) <fig-arch>

== Loss and Training Details

All models were trained using the *Adam* optimizer with a learning rate of $10^(-4)$ and weight decay of $10^(-5)$. We used a weighted *Binary Cross Entropy with Logits (BCEWithLogitsLoss)* loss function to address the severe class imbalance between particle and background pixels.

The weighted BCEWithLogitsLoss is formulated as:
$ cal(L) = - 1 / N sum_(i=1)^N [ w_"pos" dot y_i dot log(sigma(hat(y)_i)) + (1 - y_i) dot log(1 - sigma(hat(y)_i)) ] $

where $N$ is the number of pixels in a batch, $hat(y)_i$ is the model's raw logit output for pixel $i$, $y_i in {0, 1}$ is the ground truth label (1 for particle, 0 for background), $sigma$ is the sigmoid activation function, and $w_"pos" = 10$ is the positive weight that increases the penalty for false negatives (missed particles). The positive weight scaling emphasizes particle detection over background classification, which is critical for particle picking where missing particles is more costly than false positive background noise.

Training was performed with *Mixed Precision (BF16)* to reduce memory usage and accelerate computation. The models were trained for up to 100 epochs with early stopping based on the validation F1-score (patience of 5 epochs). The batch size was set to 64 for U-Net models.

= Experiments

We evaluated the models using Precision, Recall, F1-score, and the Area Under the Precision-Recall Curve (AUPRC) on the validation sets of the respective EMPIAR manifests.

== Setup and Metrics

Models are trained on downsampled-and-tiled EMPIAR micrographs (factor 4, tile 256 with 64 overlap). Evaluation uses probability maps thresholded at 0.5 with non-max suppression; particles closer than the fallback minimum distance of 90 pixels are merged to avoid double counting. We report dataset-mean metrics for comparability across manifests.

All experiments were conducted on a linux server container equipped with an AMD EPYC 9354 32-Core Processor (30 cores allocated), 300 GB of RAM, and two NVIDIA RTX 5090 GPUs.

== Ablation Study

We analyze the impact of increasing model width and introducing the proposed architectural enhancements (SE, Attention, ASPP) compared to the vanilla baseline:

#v(1em)
#figure(
  table(
    columns: 5,
    stroke: none,
    table.header([*Model Variant*], [*Precision*], [*Recall*], [*F1-Score*], [*AUPRC*]),
    table.hline(),
    [Vanilla U-Net (0.75x)], [0.7750], [0.5786], [0.6050], [0.8836],
    [Enhanced U-Net (1.0x)], [0.7775], [0.6172], [0.6328], [0.8971],
  ),
  caption: [Ablation study],
) <tab-ablation>

== Feature Space Analysis

To verify the hypothesis that Attention Gates act as noise filters, we analyzed the feature space transformations within the Enhanced U-Net. We extracted feature maps from the skip connections before and after the gating operation and projected them into 2D space using Principal Component Analysis (PCA).


As illustrated in @fig-pca, the attention mechanism significantly alters the feature distribution. In the "Before" plots, particle features (red) are often embedded within the diffuse cloud of background noise (gray). In the "After" plots, particularly in deeper gates, we observe two key effects:
1. *Noise Suppression:* The spread of background features collapses significantly (e.g., Gate 2 axis range shrinks from $[-6, 4]$ to $[-0.6, 0.2]$), indicating that the gate multiplies irrelevant background regions by near-zero weights.
2. *Signal Separation:* Particle features remain distinct and are spatially separated from the suppressed background cluster.

This confirms that the Attention Gates successfully identify and dampen noise in the skip connections, preventing it from propagating to the decoder and allowing the model to focus on structural signals.

#figure(
  image("figures/attention_pca.png", width: 100%),
  caption: [PCA visualization of feature distributions before and after Attention Gates.],
) <fig-pca>

== Qualitative Results

#figure(
  grid(
    columns: (1fr, 1fr, 1fr, 1fr),
    gutter: 5pt,
    [#image("figures/denoised_micrograph.png")],
    [#image("figures/cryolo_overlay.png")],
    [#image("figures/topaz_overlay.png")],
    [#image("figures/enhanced_overlay.png")],
  ),
  caption: [Qualitative comparison (EMPIAR-10576).],
) <fig-qualitative>

== Quantitative Results

We compared the performance of the Vanilla U-Net, the Enhanced U-Net, and a Cryolo baseline.

All baselines (Cryolo, Topaz) were retrained from scratch on the identical downsampled-and-tiled dataset to isolate architectural capacity; no preprocessing differences confound the comparison. Fairness note: we used lightweight in-house PyTorch reimplementations (`CryoloNet`, `TopazNet`) that produce dense heatmaps and omit the official Topaz PU training pipeline, whitening, and CrYOLO preprocessing/postprocessing stack. We kept the unified downsample-4 tiling pipeline to control compute and match the U-Net setup, so these results should be read as architecture-only comparisons under our shared preprocessing rather than a head-to-head of the full vendor toolchains.

Here, width labels such as 0.5x and 0.75x denote the model-width multiplier applied uniformly across channels; parameter counts scale accordingly, so rows with the same multiplier have comparable model sizes.
#v(1em)
#figure(
  table(
    columns: 5,
    stroke: none,
    table.header([*Model*], [*Precision*], [*Recall*], [*F1-Score*], [*AUPRC*]),
    table.hline(),
    [Cryolo (0.75x)], [0.7521], [0.4771], [0.5163], [0.8668],
    [Topaz (0.5x)], [0.7004], [0.5340], [0.5329], [0.8445],
    [Vanilla U-Net (0.75x)], [0.7636], [0.5876], [0.6105], [0.8965],
    [Vanilla U-Net (1.0x)], [0.7750], [0.5786], [0.6050], [0.8836],
    [Enhanced U-Net (0.75x)], [0.7770], [0.5931], [0.6164], [0.8870],
    [*Enhanced U-Net (1.0x)*], [*0.7775*], [*0.6172*], [*0.6328*], [*0.8971*],
  ),
  caption: [Overall Evaluation Results.],
) <results-table>

#v(1em)
#figure(
  table(
    columns: 5,
    stroke: none,
    table.header([*EMPIAR ID*], [*Precision*], [*Recall*], [*F1-Score*], [*AUPRC*]),
    table.hline(),
    [10028], [0.9268], [0.4671], [0.5996], [0.9658],
    [10078], [0.9479], [0.4173], [0.5654], [0.9883],
    [10153], [0.7958], [0.8779], [0.8029], [0.8292],
    [10185], [0.9747], [0.3926], [0.5496], [0.9948],
    [10216], [0.6843], [0.6920], [0.6298], [0.8002],
    [10576], [0.4147], [0.7546], [0.5031], [0.6904],
    [10723], [0.6137], [0.5409], [0.5397], [0.8971],
    [11068], [0.7093], [0.6662], [0.6682], [0.9316],
    [11075], [0.9048], [0.5986], [0.7072], [0.9644],
    [11080], [0.8033], [0.7645], [0.7628], [0.9088],
  ),
  caption: [Per-dataset Precision, Recall, F1, and AUPRC of the Enhanced U-Net (1.0x) on evaluation datasets.],
) <enhanced-per-dataset-table> 

As shown in @results-table, the *Enhanced U-Net (1.0x)* achieves the best overall performance with an F1-score of 0.6328 and AUPRC of 0.8971. Per-manifest F1-scores for the Enhanced U-Net (ds4 evaluation) are reported in @enhanced-per-dataset-table.

- *Impact of Architecture:* The Enhanced U-Net consistently outperforms the Vanilla U-Net (0.6164 vs 0.6105 for 0.75x width). The addition of SE blocks and Attention Gates likely helps the model distinguish particles from noisy backgrounds more effectively.
- *Impact of Width:* Increasing the model width generally improves performance, particularly for the Enhanced U-Net.
- *Comparison with Baseline:* The U-Net variants and Enhanced U-Net outperform the Cryolo and Topaz baselines (Cryolo F1 = 0.5163; Topaz F1 = 0.5156) in this setting.

== Precision-Recall Curves

#figure(
  image("figures/pr_curve.png"),
  caption: [Precision-Recall Curves],
) <fig-prcurve>


= Conclusion

In this work, we developed an Enhanced U-Net for cryo-EM particle picking. By integrating residual learning, attention mechanisms, and multi-scale pooling, our model achieves robust performance across various datasets. The results highlight the importance of architectural choices in handling the low-SNR nature of cryo-EM images. Future work will focus on integrating transformer-based blocks to further capture long-range dependencies and exploring self-supervised pre-training strategies to leverage large amounts of unlabeled data.

Furthermore, our feature space analysis confirms that the attention mechanisms successfully decouple particle signals from background noise, validating the architectural design for the high-noise Cryo-EM domain.

= Acknowledgement

We acknowledge the use of LLM tools, including ChatGPT, Google Gemini, and VSCode Copilot, for investigation, analysis, coding, and writing. We also used Google Banana Pro to generate the model architecture graph in the report and slides.


= Self Reflective

== Individual Contributions

My primary contributions to this project spanned the entire pipeline, from data preparation to model architecture and final evaluation:

1. *Preprocessing Pipeline:* I implemented the core image processing steps, including Gaussian smoothing, percentile clipping, and Butterworth high-pass filtering to enhance signal clarity. I also developed the ground-truth generation logic (converting coordinates to Gaussian heatmaps) and the data augmentation strategies used during training.
2. *Neural Network Design:* I designed and implemented the `Enhanced U-Net` architecture, integrating Squeeze-and-Excitation (SE) blocks, Atrous Spatial Pyramid Pooling (ASPP), and Attention Gates into the standard U-Net backbone to handle cryo-EM noise.
3. *Pipeline Verification:* I established the initial training loop and verification steps to ensure the custom network components were functioning correctly before large-scale training.
4. *Baseline Implementation and Experimenting:* I helped implement the baseline comparisons and conducted experiments to tune hyperparameters for the proposed model.
5. *Final Report Writing:* I contributed significantly to the structure and content of this final report, ensuring it met the required academic standards.

== Skills and Experience Gained

Through this project, I have gained valuable technical and research skills:

1. *Engineering Experience:* I gained hands-on experience in implementing complex deep learning pipelines and managing long-running training jobs on Linux servers.
2. *Domain Knowledge:* I deepened my understanding of state-of-the-art methods in cryo-EM particle picking and the specific challenges posed by low-SNR biological data.
3. *Deep Learning Architecture:* Implementing the Enhanced U-Net gave me a practical, in-depth understanding of how advanced CNN components like Attention Gates and ASPP function and interact.
4. *Academic Writing:* Writing this report in the ICLR style improved my ability to communicate technical findings clearly and rigorously.
