# Neural Temporal Upscaling

<a href="https://github.com/eldnach/neural-temporal-upscaler">https://github.com/eldnach/neural-temporal-upscaler</a>

<p class="lead">This article recaps my journey to implement a <strong>machine-learning temporal upscaler</strong> for realtime engines. I will share various tips and tricks to optimize the model's training and inference.

<figure>
  <img width="100%" src="  https://github.com/eldnach/neural-temporal-upscaler/blob/main/Documentation~/images/cat_bilinear_vs_neural.png?raw=true" alt="Unity upscale">
  <figcaption>Unity Atrio: 960x540 rendering upsampled to 1920x1080 /w neural upscaling</figcaption>
</figure>

The model extracts latent features from color and depth using a low-res U-Net. The features are upscaled with jitter-aware bilinear sampling and passed through a high-res convolutional layer.

The network's reconstruction and the raw jittered samples are accumulated over time. The model output is a full-res reconstruction of the current frame, helping the accumulator fill the gaps during history resets. This gives a temporally stable image, minimizing the ghosting and smearing artifacts common with temporal upscalers like STP:

<figure>
  <img width="100%" src="https://github.com/eldnach/neural-temporal-upscaler/blob/main/Documentation~/images/cats_stp_neural.png?raw=true" alt="Cat and lucky cat: native vs STP vs neural">
  <figcaption>Temporal stability: Native (1080p) vs STP &amp; Neural (540p → 1080p)</figcaption>
</figure>

<figure>
  <img width="100%" src="https://github.com/eldnach/neural-temporal-upscaler/blob/main/Documentation~/images/cat_headturn_stp_vs_neural.gif?raw=true" alt="Animated cat: native vs STP vs neural">
</figure>

<figure>
  <img width="100%" src="https://github.com/eldnach/neural-temporal-upscaler/blob/main/Documentation~/images/cat_headturn_eye_stp_vs_neural_slow.gif?raw=true" alt="Animated cat: native vs STP vs neural">
</figure>
  
## Lessons learned

Before diving into the details, here are the biggest challenges I faced when building this model:

<strong>1. Defining the right error and loss functions.</strong>

Temporal upscaling is a careful balance of extracting detail, sharpening and maintaining temporal stability. Picking the right loss functions was the hardest part, and where I saw the biggest impact on image quality. This article covers the loss functions I ended up with and why they are important.

<strong>2. Temporal shenanigans.</strong>

Temporal anti-aliasing is a tricky thing to get right. Standard TAAU on its own is not too complicated, but getting it to work nicely with a neural reconstruction took some time. Negating the jitter requires sampling, which necessitates filtering and blurs the image. To make feature extraction sharp and precise, I ended up running the U-Net on the jittered input (nearest sampling), and only negated the jitter later during upsampling.

<strong>3. Building a robust training pipeline with plenty of logging.</strong>

Training is a long process, which makes iteration painfully slow. The only way to quickly track progress is to carefully log all parts of your training. Make sure you record the various error and loss functions (see examples in this article). Tracking the impact of each input feature is also very useful.

I also recommend starting with trainer optimizations. The faster you can train, the faster you can iterate and improve. Running out of storage space can be a big pain as well. The article covers techniques like data cropping and sequencing, which really helped me accelerate.

## Low resolution feature extraction

The first pass reads the model's inputs (LR color + depth) and runs them through a 2-level U-Net at low resolution:

1. Two downsampling layers, each a 3×3 convolution (8 features) followed by a 2×2 average-pool, reduce the resolution to a quarter of the input.
2. A bottleneck convolution produces 8 features at the coarsest scale.
3. The network then upsamples the features back to input resolution with nearest sampling. Each step adds a residual skip connection from the matching downsampling layer, preserving edge detail before another 3×3 convolution.

The U-Net works on the current frame's jittered input. From my tests, nearest sampling is enough and produces sharper results.

<figure>
  <img width="90%" src="images/feature-extracton.png" alt="Feature extraction">
  <figcaption>Feature extraction</figcaption>
</figure>

All convolutions use a 3×3 kernel with a ReLU activation. The output of this pass is a low-resolution feature map (width × height × 8) that captures the relevant characteristics of the input image at multiple scales.

## High-resolution frame reconstruction

The next pass reads the 8 low-res features and upsamples them to screen resolution with a jitter-aware ×2 bilinear upsample. We negate the sub-pixel jitter offset from our pixel coordinate to minimize flickering and stabilize our reconstruction.

In addition to the 8 latent features, we also concatenate addition inputs to the high-resolution 1×1 convolution layer:
- Motion-warped color history
- Temporal luma delta
- Current frame's jitter offset

Similarly to temporal upscalers, we retrieve the last frame's motion-warped color by sampling the history buffer with a motion vector offset. Subtracting the motion vector offset from the screen coordinates will negate camera motion, and ensure we are sampling the history buffer at the previous frame's coordinates.

```
// Reproject: sample last frame's color. Subtracting the motion vector negates camera/object motion
float2 prevUV  = uv - motionVector;
float3 warpedHistory = SampleHistory(historyBuffer, prevUV);   // tonemapped-YCoCg
```

We also calcualte the "temporal luma delta", which is the difference in luminance between the current frame's (input) color and the motion-warped history buffer.

```
// Temporal luma delta: 
float lumaDelta = inputColor.x - warpedHistory.x;   
```

The layer outputs 3 channels: Y, Co, and Cg. These channels represent our pixel's luminance and chrominance (more details on this in the "Color Space" section). 

<figure>
  <img width="100%" src="images/frame-reconstruction.png" alt="Frame reconstruction">
  <figcaption>Frame reconstruction</figcaption>
</figure>

The high-resolution layer uses a 1×1 kernel. The upsampled U-Net features already carry the spatial context of their neighbourhood, so the layer only needs to mix channels per pixel. Based on my tests, compared to a 3×3 kernel, the accumulated image quality is the same, while the upscaler's GPU cost went down by around 50%.

## Temporal accumulation

The reconstruction is blended with the history buffer using a temporal anti-aliaser.  This allows the upscaler to gradually refine the image across multiple frames, building up sub-pixel data at different jitter offsets.

```
float3 Accumulate(float3 R, float3 H, uint N)
{
    // N is the per-pixel sample count, resets to 0 on disocclusion and capped at Nmax (64):
    float alpha = (float)N / (float)(N + 1);      

    //  temporal accumulation = α·history + (1−α)·reconstruction
    float3 outY;
    outY.x = alpha * H.x + (1.0 - alpha) * R.x;   // luminance Y
    outY.y = alpha * H.y + (1.0 - alpha) * R.y;   // chrominance Co
    outY.z = alpha * H.z + (1.0 - alpha) * R.z;   // chrominance Cg
    return outY;   //  Blended output (and next frame's history)
}
```

The upscaler will temporally accumulate newly reconstructed subsamples across frames and generate crisp edges:

<figure>
  <img width="100%" src="images/foliage.png" alt="Foliage upscale">
</figure>

The motion-warped history color can be stale or disoccluded and "ghosting" can occur when the motion-warped color bilinearly filters two surfaces together. This isssue is resolved by clamping the history sample to the low-resolution input's color neighborhood.

The clamp box is built from the mean and standard deviation of the 3×3 input neighborhood. The clamp adapts to motion: a still pixel accepts history up to 2 standard deviations from the mean, to keep its accumulated detail, and this tightens to 0.75 standard deviations as motion approaches a quarter of a pixel, where stale history is most likely.

```
float3 ClampHistory(float3 history, float3 neighborhood[9], float motionPx)
{
    // Mean and standard deviation of the 3x3 input neighborhood (tonemapped YCoCg)
    float3 m1 = 0, m2 = 0;
    for (int i = 0; i < 9; i++) { m1 += neighborhood[i]; m2 += neighborhood[i] * neighborhood[i]; }
    m1 /= 9.0;  m2 /= 9.0;
    float3 sd = sqrt(max(m2 - m1 * m1, 0.0));

    // Box width in standard deviations: 2.0 when still, 0.75 at a quarter pixel of motion
    float width = lerp(2.0, 0.75, saturate(motionPx / 0.25));

    // Clamp the history sample into the box
    return clamp(history, m1 - width * sd, m1 + width * sd);
}
```

The reconstruction gives a full-resolution image to fall back on when history is rejected or reset, which minimizes ghosting and smearing compared to traditional TAAU.

<figure>
  <img width="100%" src="https://github.com/eldnach/neural-temporal-upscaler/blob/main/Documentation~/images/cats_stp_neural.png?raw=true" alt="Cat and lucky cat: native vs STP vs neural">
  <figcaption>Temporal stability: Native (1080p) vs STP &amp; Neural (540p → 1080p)</figcaption>
</figure>

In addition to the network's reconstruction, the raw jittered input samples are also blended into the accumulator. Each low-res sample is placed at its jittered position on the high-res grid. Every high-res pixel gathers the nearby samples, weighs them by distance (from pixel center) and calculates a weighted average. The weight falls off with a Gaussian curve. The raw samples add sub-pixel detail and give a sharper image.

```
float3 SplatAccumulate(float3 history, inout float historyWeight, float3 reconstruction, float2 pixelPos)
{
    float3 sum       = historyWeight * history + 0.25 * reconstruction;   // the reconstruction has a fixed weight
    float  weightSum = historyWeight + 0.25;

    // Gather the 4x4 nearest low-res samples (x2 upscale)
    for (int j = 0; j < 4; j++)
    for (int i = 0; i < 4; i++)
    {
        // The sample's position on the high-res grid, shifted by this frame's jitter
        float2 samplePos = 2.0 * (lrBase + float2(i - 1, j - 1)) + 1.0 - 2.0 * jitter;
        float2 d = pixelPos - samplePos;

        // Gaussian weight: 1.0 when the sample lands on the pixel, falling off with distance
        float w = exp(-dot(d, d) / (2.0 * sigma * sigma));   // sigma = 0.5 high-res pixels

        sum       += w * LoadLRSample(lrBase + int2(i - 1, j - 1));
        weightSum += w;
    }

    // The blended weight becomes next frame's history weight (capped at 32)
    historyWeight = min(weightSum, 32.0);
    return sum / weightSum;
}
```

## Color space

When using RGB, all three channel will hold important spatial data such as edges and borders. The network will need more capacity to learn the relevant correlations across channel. Instead of operaeting in RGB, we can simplify the training process by transforming our input into the YCoCg color space. 'Y' encodes our pixel's luminance, while 'Co' and 'Cg' encode our pixel's orange and green chrominance. 

When using YCoCg, the network can prioritize Luminance to easily learn and reconstruct spatial geometry, lighting and texture features. This allows us to generate a sharper and more detailed image with a smaller network.

<figure>
  <img width="100%" src="images/ycocg.png" alt="YCoCg">
  <figcaption>YCoCg color space </figcaption>
</figure>

The YCoCg encoding is applied using the following matrix:

<div class="eq-small">
\[
\begin{bmatrix} Y \\ Co \\ Cg \end{bmatrix} =
\begin{bmatrix} 1/4 & 1/2 & 1/4 \\ 1/2 & 0 & -1/2 \\ -1/4 & 1/2 & -1/4 \end{bmatrix}
\begin{bmatrix} R \\ G \\ B \end{bmatrix}
\]
</div>

The network will perform all feature extraction and upscaling in the YCoCg color space. Once the network's prediction is ready, we simply decode and unpack the YCoCg value back to 3 separate RGB channels, using the inverse matrix:

<div class="eq-small">
\[
\begin{bmatrix} R \\ G \\ B \end{bmatrix} =
\begin{bmatrix} 1 & 1 & -1 \\ 1 & 0 & 1 \\ 1 & -1 & -1 \end{bmatrix}
\begin{bmatrix} Y \\ Co \\ Cg \end{bmatrix}
\]
</div>

When using YCoCg encoding, we can manually weigh the different components of our model's output, and give higher importance to changes in luminance ('Y') over changes in chrominance ('Co', 'Cg'). This will teach our model to prioritize sharper edges and detail over minute color differences:

<div class="eq">
\[
\text{Loss} = w_Y \cdot L_1(Y) + w_{Co} \cdot L_1(Co) + w_{Cg} \cdot L_1(Cg)
\]
</div>

## Tonemapping

The upscaling network will execute prior to image post processing effects, such as tone mapping and bloom. This means our network must consume the lit color buffers in an HDR (linear) value range.

Training a network to perform feature extraction and upscaling in a large and unbounded range is less than ideal. The network will have to run through many training iterations, slowly increasing the kernel weights to high magnitude, so the network can output sufficiently high luminance values for intensely lit and emissive surfaces.

More importantly, our trainer's loss function (calculating the prediction error and loss for each training step) will produce a very high error when encountering high luminance values in our training data set. This can easily blow up our network's gradient, causing the network to overshoot and regress learning.

A much simpler solution is to run our network using a normalized [0,1] value range. To achieve this, we simply run our network's color inputs and outputs through a tonemapper:

<figure>
  <img width="100%" src="images/tonemapping.png" alt="Tonemapping">
  <figcaption>Reinhard, Logarithmic and HLG tonemapping </figcaption>
</figure>


We can choose the most optimal tonemapping function to best fit our content. In this example, I chose to implement a bounded <strong>Reinhard-Gamma</strong> tonemapper:

<div class="eq">
\[
E(Y) = \left[ \left( \frac{Y}{1 + Y} \right) \cdot \left( 1 + \frac{Y}{L_{max}^2} \right) \right]^{\frac{1}{\gamma}}
\]
</div>

The upper bound (Lmax) sets the brightest luminance the tonemapper can represent. This project uses a fixed Lmax of 2.5, shared by the trainer and the runtime, so both encode color identically.

Reinhard-Gamma outputs a wide value range for darks and midtones. But as the input value gets closer to the remapper's ceiling, the output's value range begins to shrink. This will reduce our network's ability to produce very high luminance values in great precision. But since the vast majority of pixels in our training dataset lay within the dark-midtone range, this is an acceptable trade off.

<figure>
  <img width="100%" src="images/reinhard.png" alt="Tonemapping">
  <figcaption>Reinhard tonemapper</figcaption>
</figure>

Once our network's prediction is ready, we need to remap our value back to linear space. This is achieved by applying an inverse of the tonemapper:

<div class="eq">
\[
Y = \frac{E^{\gamma} \cdot L_{max}^2}{L_{max}^2 - E^{\gamma}(1 + L_{max}^2)}
\]
</div>

Another option would be to use a <strong>normalized Log</strong> tonemapper which provides a very wide range and precision for high luminance values. But this would regress image quality for dark and mid-range luminance, which is not acceptable in most cases. 

<figure>
  <img width="100%" src="images/log.png" alt="Tonemapping">
  <figcaption>Logarithmic tonemapper</figcaption>
</figure>

A third option for high-luminance content is using a more complex <strong>Hybrid-Log-Gamma</strong> (HLG) tonemapper. HLG uses a gamma curve for dark/mid-range values and switches to a logarithmic curve for high luminance. This maintains a better balance for both mid and high tones compared to normalized Log.

## Capture rig

To build our training pipeline, we need to first implement a training simulation and extract the needed image data from our rendering engine. This must be done carefully so there are no mismatches. Keep an eye on texture formats, coordinate spaces and orientation.

We start by injecting additional "capture" passes within our existing render pipeline. These passes will copy the needed buffer data from the GPU and save the captured images to disk:

1. Low res color input
2. Low res depth
3. Low res motion vectors
4. High res color target
5. Per-frame jittering offset

We render our simulation using two scenarios: a fly through of our 3D environment and a static camera. The first scenario will generate a range of motion vector magnitudes by varying the camera speed throughout the capture. The second scenario uses a static camera, and will focus our network's training on sub-pixel reconstruction using the per frame jittering offset.

Our capture rig uses two cameras with a synchronized transformation. The first camera will capture our model's inputs, rendering all passes at half res. The second camera renders the same sequence in parallel using a full res framebuffer. This pass enables MSAAx8 to improve the image quality.

<figure>
  <img width="90%" src="images/bistro-capture.gif" alt="Bistro flythrough">
  <figcaption>Left: high resolution camera (4K), Right: low resolution camera (1080p)</figcaption>
</figure>

When using an HDR rendering pipeline, the color capture pass must be injected prior to the tonemapping and post processing pass. This allows us to extract the renderer's <em>lit color</em> using a floating point buffer format. My example implements a GPU-copy ("blit") pass, writing the data to a temporary buffer using a 16-bit per channel floating point format. The temp buffer is then serialized to disk using the tinyexr library and saved as .EXR file format.

I used a lossless and high precision format for the color, motion vector and depth. Captures grow quickly. In my example, a relatively small capture of 512 frames occupied around 35GB in storage.

We also record a manifest file alongside our training data. This file is loaded by the training framework to initialize training using the correct configuration. Each entry serializes a relative path to the training samples along with the frame's jitter offset:

```json
{
  "scene": "Capture",
  "frame_count": 512,
  "hr_width": 3840,
  "hr_height": 2160,
  "lr_width": 1920,
  "lr_height": 1080,
  "downsample_factor": 2,
  "color_space": "linear-hdr",
  "motion_convention": "uv_current_minus_previous",
  "jitter_units": "texel_lr_px",
  "samples": [
    {
      "frame": 0,
      "lr_color": "lr/000000.exr",
      "lr_depth": "lr_depth/000000.exr",
      "motion": "mv/000000.exr",
      "target": "hr/000000.exr",
      "jitter": [
        0.0,
        -0.1667
      ]
    },
  ]
}
```

## Data cropping

The first task of our training engine is <strong>loading the data set</strong>. Attempting to front-load any reasonably sized data set will consume too much memory. Our training engine will quickly run OOM and crash.

I worked around this with a cropping data loader. The trainer initializes by loading a quarter-view of the input data. Every 1000 training steps or so, the trainer will reload a different region of the input data set from disk. Over time, the trainer will iterate over all of the data samples:

<figure>
  <img width="100%" src="images/training-cropper.png" alt="Training crop loader">
  <figcaption>Training data cropping</figcaption>
</figure>

We can use the cropped data loader to train our model using a large number of high resolution frames, while keeping memory usage to a minimum.

## Data sequencing

The training engine will iterate over the data set frame-by-frame, using the data as model inputs and target reference. Iterating over a large data set will increase the training time and difficulty. Training the network using the same sequence, over and over again, will also bias our network's learning towards certain animations. 

Data sequencing is used to speed up training and randomize the inputs. The trainer operates on a smaller data window which progressively increases over the intitial 50% of training steps. Every N frames (N = Sequence size) the trainer will switch to a different sequence:

<figure>
  <img width="100%" src="images/data-sequencing.png" alt="Training data sequencer">
  <figcaption>Training data sequencing</figcaption>
</figure>

The shortest training window is tied to the sub-pixel jitter pattern. The temporal accumulator converges by averaging the reconstruction across the jitter phases, so the accumulated result only equals the anti-aliased target once a sequence has covered a full cycle of jitter offsets. This model uses a Halton sequence of 32 phases (for a ×2 upscale), so the minimum sequence length is 32 frames.

## Output loss

At every training step, the engine compares the network's output against the high-resolution reference and computes the prediction error:
<figure>
  <img width="100%" src="images/training-snapshot.png" alt="Training snapshot">
  <figcaption>From left to right: Model prediction, Target and Error</figcaption>
</figure>

Rather than using a single error term, the loss is a weighted sum of several terms, each shaping a different aspect of the output. All terms are computed in the tonemapped YCoCg space (see "Tonemapping" and "Color space"). The first term guides the model's output to match the reference.  

<div class="eq">
\[
e_\text{out} = Output - Target
\]
</div>

We compare the model's prediction (per YCoCg channel) to the target reference and calculate the prediction error and Huber loss (described in the next section). This model sets the luminance weight to 4 and chromatic weights to 1, prioritizing edge and detail generation over chromaticity.
<div class="eq">
\[
L_\text{out} = w_Y \cdot L_1\big(e_Y\big) + w_{Co} \cdot L_1\big(e_{Co}\big) + w_{Cg} \cdot L_1\big(e_{Cg}\big)
\]
</div>

The error and loss values are recorded during training and saved to a log. This is used to visualize and monitor the network's learning across training steps and model iterations:
<figure>
  <img width="100%" src="images/output-loss.png" alt="Output loss trajectory">
  <figcaption>Output loss</figcaption>
</figure>

Loss is minimized fairly quickly, but spikes whenever the loader switches to a new sequence or crop region: the accumulator restarts without history, and the network sees new content. 

## History loss

The history loss term is added to penalize the network for drastic changes in output-history delta compared to the reference data:

<div class="eq">
\[
e_t = \big(O_t - \text{warp}(O_{t-1})\big) - \big(T_t - \text{warp}(T_{t-1})\big)
\]
</div>

We first calculate the delta in the model's prediction/history. Then calcuate the delta in the target reference. If the deltas match, the temporal error is zero. The history loss is used for reconstruction consistency during motion. This term is only active when history exists (skipped on the first frame and at disocclusions).

<div class="eq">
\[
\text{L}_\text{history} = w_Y \cdot L_1(e_Y) + w_{Co} \cdot L_1(e_{Co}) + w_{Cg} \cdot L_1(e_{Cg})
\]
</div>

<figure>
  <img width="100%" src="images/history-error.png" alt="History error trajectory">
  <figcaption>History error</figcaption>
</figure>

## Sharpness loss

To stop high-frequency detail from regressing toward a blurry mean, we add an edge-matching term on luminance. It compares the luma difference between a pixel and each of its neighbours:

<div class="eq">
\[
e_\text{sharp} = \big(O_\text{neighbour} - O_\text{center}\big) - \big(T_\text{neighbour} - T_\text{center}\big)
\]
</div>

The gradient delta between the output and target is used to calculate L1 loss. This is repeated for every neighbour pixel and summed: 

<div class="eq">
\[
L_\text{sharp} = \sum_{\text{neighbours}} L_1\big(e_\text{sharp}\big)
\]
</div>

This makes the output reproduce the reference's edges at full contrast, instead of blurring them. The same term is repeated with neighbours 2 and 4 pixels away (at half weight), so the output also matches the reference's coarser detail and not only its finest edges.

<figure>
  <img width="100%" src="images/sharpness-error.png" alt="Sharpness error trajectory">
  <figcaption>Sharpness error</figcaption>
</figure>

## Reconstruction loss

The losses above are computed on the accumulated output. Once history exists, the accumulator can hide a weak reconstruction behind good history. A small extra term compares the network's raw reconstruction (R), before blending, directly against the target:

<div class="eq">
\[
e_\text{recon} = R - Target
\]
</div>

<div class="eq">
\[
L_\text{recon} = 0.1 \cdot \big( w_Y \cdot L_1(e_Y) + w_{Co} \cdot L_1(e_{Co}) + w_{Cg} \cdot L_1(e_{Cg}) \big)
\]
</div>

This keeps the reconstruction sharp on its own, giving better image quality when history resets, during disocclusions and fast motion.

## Huber (Smooth L1 loss)

Every term uses the Huber loss rather than a plain squared error:

<div class="eq">
\[
L_1(x) =
\begin{cases}
\tfrac{1}{2}x^2 & |x| \le \delta \\[4pt]
\delta\left(|x| - \tfrac{1}{2}\delta\right) & |x| > \delta
\end{cases}
\]
</div>

Errors below the threshold (0.5) are squared, giving smaller and smaller corrections as the network gets closer to the target. Errors larger than 0.5 grow linearly (instead of squared). This makes training more robust to a few outlying pixels with high error. A single very bright or disoccluded pixel can not dominate a batch and blow up the gradient. Combined with the Reinhard-Gamma tonemapping, which already compresses the HDR range into [0,1] range, the loss stays in a stable and bounded range throughout training.

## Model export and inference

After training is done, the trained model weights are serialzied into a binary file format.  The trainer also saves a model description file using the .json format. This file includes a list of properties which will be used to configure, load and run our model's inference in the game engine:

```json
{
  "scene": "AtrioCapture",
  "trainer": "pytorch",
  "arch": {
    "in": 4,
    "hidden": [8,8,8,8,8],
    "kernel": 3,
    "hr_kernel": 1,
    "params": 3177,
    "structure": "unet2_lr_features_hr_reconstruct"
  },
  "lr_net": {
    "downsample": "avgpool2x2",
    "skip": "residual_add",
    "type": "unet2",
    "upsample": "nearest2x"
  },
  "output_space": "ycocg",
  "history_clamp": 2.0,
  "history_clamp_moving": 0.75,
  "tonemap": {
    "gamma": 2.2,
    "lmax": 2.5,
    "mode": "bounded_reinhard"
  }
  .....
}
```

The next step is to implement a custom upscaling pass and inject it within the render pipeline. This is done using the dedicated 'IUpscaler' interface provided by Unity in the latest SDK versions:
```
// Register a custom upscaler in the URP Asset's "Upscaling Filter" dropdown
public class NeuralUpscaler : AbstractUpscaler
{
    public override string name       => "Neural Upscaler (IUpscaler)";
    public override bool   isTemporal => true;            // we consume motion vectors + a history buffer
    public override UpscalerOptions options => _options;  // settings surfaced in the inspector

    // Set the per-frame sub-pixel jitter 
    public override void CalculateJitter(int frame, float ratio, out Vector2 jitter, out bool allowScale)
    {
        jitter = NeuralJitter.Offset(frame);   // Halton(2,3), 32-phase, ±0.5 LR-px
        allowScale = false;
    }

    // Bias LR texture sampling to match the capture-time mip bias (the capture rig also renders at -1)
    public override float CalculateMipBias(Vector2Int pre, Vector2Int post)
        => -1f;

    // Inject the compute passes into the render graph (binds LR color, depth and motion vectors)
    public override void RecordRenderGraph(RenderGraph graph, ContextContainer frameData)
    {
        // ... acquire inputs, then dispatch the kernels below ...
    }
}
```

Neural inference is embedded within a compute shader written in HLSL. The network is imlpemented using multiple kernels for the low and high resolution passes: 
```
// Low-resolution U-Net (feature extraction)
#pragma kernel UNetEncodeLR    // encode LR color + depth, first 3x3 convolution + ReLU, 2x2 average-pool
#pragma kernel UNetConv8Pool   // 3x3 convolution + ReLU, fused with the 2x2 average-pool (downsample)
#pragma kernel UNetConv8       // 3x3 convolution + ReLU (bottleneck)
#pragma kernel UNetConv8Up     // x2 upsample + residual skip-add, fused with the next 3x3 convolution

// High-resolution reconstruction
#pragma kernel FusedHRPointSplat  // reproject history, x2 feature upsample, HR 1x1 conv, splat + blend with history

// Each frame dispatches the kernels in order:
//   UNetEncodeLR -> UNetConv8Pool -> UNetConv8 -> (UNetConv8Up)x2   // LR features
//   -> FusedHRPointSplat                                           // HR output + history
```

The trained model weights are loaded in Unity using a C# script and set as storage buffers for the neural kernels:
```
// The trained weights are exported as one flat float32 blob
byte[] bytes = options.weights.data;                 
var floats = new float[bytes.Length / 4];
Buffer.BlockCopy(bytes, 0, floats, 0, bytes.Length); 

// Upload to a GPU storage buffer
_weights = new ComputeBuffer(floats.Length, sizeof(float));
_weights.SetData(floats);

// Bind it to the kernels that consume the model weights
cmd.SetComputeBufferParam(cs, kUNetConv, "_Weights", _weights);
cmd.SetComputeBufferParam(cs, kFusedHR,  "_Weights", _weights);
```

After implementing the IUpscaler interface, the neural upscaler will be available through Unity's "Upscaling Filter" settings. When enabled, the network will run prior to post-prcoessing and upscale the render pipeline's color buffer to the display resolution:
<figure>
  <img width="100%" src="images/upscaler-selection.gif" alt="Sponza upscale">
</figure>
