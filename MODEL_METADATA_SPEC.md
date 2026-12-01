# Model Metadata Specification

A language-agnostic, declarative contract that describes how a model must be
**preprocessed**, **run**, and **postprocessed**, and what its **outputs** mean.

The goal of this specification is to remove `model_type` as the single
discriminator that selects a Python `Model` subclass. Instead, each concern
(preprocessing, inference I/O, postprocessing, output interpretation) is
described by explicit metadata so that **one generic pipeline per `task`**
(classification, detection, instance segmentation, semantic segmentation) — or
any client that does **not** share the `model_api` codebase (C++, Rust, JS, …) —
can reproduce the exact pipeline from the metadata alone.

**Design goal — one generic pipeline per task.** The aim is _not_ a single
universal engine that covers every task with one code path. It is a **separate
generic pipeline per `task`**, where:

- the pipeline MAY implement the task's own algorithms (e.g. the YOLO decode, the
  SSD box decode) **once**, inside the pipeline;
- the pipeline MUST NOT branch on model identity (`if model_type == …`) — **all
  per-model variation is expressed as metadata values** (`decoder`,
  `mask_postprocess`, `activation`, `decoder_constants`, …) that the pipeline reads.

Under this goal every current task is metadata-drivable. All models are re-exported
to carry this metadata; the decoder that needs **extra care** during that export
is the YOLO family (`YOLOX`, Ultralytics `YOLOv5`/`v8`/`11`), whose wrappers
currently derive parameters at load time by **inspecting the OpenVINO graph or
tensor shapes**, or hardcode them (see [`decoder_constants`](#decoder_constants)).
Those values simply have to be captured explicitly as metadata during the same
re-export, since static RT-info cannot reproduce the introspection.

All properties defined by this contract live under the dedicated
`model_metadata` root element runtime-info block. Keeping the new contract
beneath this single root prevents collisions with properties written by the legacy metadata format.
These properties are represented as structured XML elements rather than flattened into serialized
strings. Each scalar is serialized as a `value` attribute on its element;
objects use child elements named for their fields; lists use `item0`, `item1`,
etc. child elements in order. Scalar lexical forms follow the property's
declared type (for example, `true`/`false` for booleans and decimal notation
for numbers). For example:

```xml
<model_metadata>
    <metadata_schema_version value="1.0.0" />
    <task value="detection" />
    <input_roles>
      <image value="input_tensor" />
    </input_roles>
    <decoder_constants>
      <strides>
        <item0 value="8" />
        <item1 value="16" />
        <item2 value="32" />
      </strides>
    </decoder_constants>
</model_metadata>
```

OpenVINO RT-info supports nested maps, which are serialized into the model's
XML representation. The XML structure rooted at `model_metadata` defined
here is the wire format for this contract.

> **Disclaimer — two-phase rollout.** This transformation is delivered in two
> phases:
>
> 1. **Phase 1 — Original models with pre-trained weights.** The public,
>    pre-trained checkpoints (torchvision, timm, Ultralytics, and the getitune
>    recipes exported with their original pre-trained weights) are re-exported to
>    carry the metadata defined here.
> 2. **Phase 2 — Models fine-tuned in Geti.** The same models after
>    task-specific fine-tuning in Geti (custom label sets, datasets, and
>    thresholds).

## Execution plan

### Original models (Phase 1)

1. After the contract is finalized, new library called `getipredict` is introduced in Geti repository.
   It must replace existing `model_api` pipelines with a new contract support only.
   Previous model metadata format support will remain in `model_api` for backward compatibility.
   At this step only part of new contract related to original models inference can be implemented.
2. Module `model_converter` from Model API repository is moved to Geti repository as a library and renamed to `geticonvert`.
   It must write both the old and new metadata formats to the exported models for backward compatibility.
   After that all original models and be executed using new contract, all other clients can utilize it as well.

### Fine-tuned models (Phase 2)

1. Library `getipredict` is extended to support all new contract fields including ones related to Geti fine-tuned models.
2. Library `getitune` is updated to write both the old and new metadata formats to the exported models for backward compatibility.
3. Geti is switched to use new `getipredict` library for inference.

---

## Table of Contents

1. [Pipeline stages](#pipeline-stages)
2. [Compatibility properties](#compatibility-properties)
   - [`metadata_schema_version`](#metadata_schema_version)
   - [`task`](#task)
3. [Preprocessing properties](#preprocessing-properties)
   - [`input_layout`](#input_layout)
   - [`embedded_pre_processing`](#embedded_pre_processing)
   - [`resize_type`](#resize_type)
   - [`input_dtype` / `interpolation_mode` / `pad_value`](#input_dtype--interpolation_mode--pad_value)
   - [`orig_height` / `orig_width`](#orig_height--orig_width)
   - [`mean_values` / `scale_values` / `input_color_format`](#mean_values--scale_values--input_color_format)
   - [`intensity_config`](#intensity_config)
4. [Input / output contract](#input--output-contract)
   - [`input_roles`](#input_roles)
   - [`output_roles`](#output_roles)
   - [`output_layout`](#output_layout)
5. [Postprocessing properties](#postprocessing-properties)
   - [`activation`](#activation)
   - [`decoder`](#decoder)
   - [`box_format`](#box_format)
   - [`label_shift`](#label_shift)
   - [`mask_postprocess`](#mask_postprocess)
   - [`nms` and NMS parameters](#nms-and-nms-parameters)
   - [Threshold parameters](#threshold-parameters)
   - [Task-specific output options](#task-specific-output-options)
   - [`decoder_constants`](#decoder_constants)
6. [Output description](#output-description)
   - [Result types (not metadata)](#result-types-not-metadata)
   - [Result field semantics](#result-field-semantics)
   - [`labels`](#labels)
7. [Per-model mapping table](#per-model-mapping-table)
   - [Additional wrappers](#additional-wrappers)
8. [Governance notes for external clients](#governance-notes-for-external-clients)

---

## Pipeline stages

Each property in this document is tagged with the stage(s) it affects:

| Stage      | Meaning                                                                                   |
| ---------- | ----------------------------------------------------------------------------------------- |
| **Compat** | Negotiated before anything runs; decides whether the client can execute the model at all. |
| **Pre**    | Preprocessing — transforming the raw input into the model's input tensor(s).              |
| **Infer**  | Inference — mapping named roles onto the real input/output tensors.                       |
| **Post**   | Postprocessing — decoding raw output tensors into a structured result.                    |
| **Output** | Interpretation of the final result values (units, ranges, coordinate frames).             |

---

## Compatibility properties

Compatibility is negotiated on the pair **(`metadata_schema_version`, `task`)**
plus the detailed per-stage fields.

### `metadata_schema_version`

- **Stage:** Compat
- **Type:** string (semver, e.g. `"1.0.0"`)
- **Possible values:** any valid semantic version.
- **Description:** Version of this specification that the metadata conforms to.
- **What it does:** A client compares the **major** version against the versions
  it implements. If the major is unknown, the client MUST refuse to run the model
  rather than guess. Minor versions may add optional fields or decoder values
  without changing existing meanings; clients that do not support a newly added
  value MUST reject that model as unsupported. Patch versions do not change the
  schema or behavior.
- **Used by:** **All models.** Every model carries it so any client can decide,
  before touching tensors, whether it understands the metadata vocabulary at all.
- **Required:** Yes.

### `task`

- **Stage:** Compat / Output
- **Type:** enum string
- **Possible values:** `classification`, `semantic_segmentation`, `detection`,
  `instance_segmentation`.
- **Description:** The semantic family of the model. Determines which task
  pipeline runs and therefore which result type is returned (see
  [Result types](#result-types-not-metadata)).
- **What it does:** Selects the output data structure and the high-level contract,
  and is the primary token a client negotiates on. It does **not** by itself fix
  the decoder — that comes from `decoder` and the other explicit
  fields. Replaces the heuristic in `Model.detect_model_type`.
- **Used by:** **All models**, with a distinct value each: Classification →
  `classification`, Semantic Segmentation → `semantic_segmentation`, SSD/YOLO family → `detection`,
  MaskRCNN/DETRInstSeg → `instance_segmentation`. Needed because it is the primary
  capability-negotiation token and picks the result family.
- **Required:** Yes.

---

## Preprocessing properties

### `input_layout`

- **Stage:** Pre
- **Type:** enum string
- **Possible values:** `NCHW`, `NHWC`.
- **Description:** The axis order of the model input tensor.
- **What it does:** Determines the layout transform applied after resize/normalize.
- **Used by:** **All models.** Needed so the client transposes the preprocessed
  tensor to match the model input.
- **Required:** Yes.

### `embedded_pre_processing`

- **Stage:** Pre
- **Type:** boolean
- **Possible values:** `true`, `false`.
- **Description:** Whether the specified preprocessing, including resize,
  intensity processing, channel repetition, and normalization where applicable,
  was **baked into the model graph at export time**.
- **What it does:** Three cases must be distinguished:
  1. `embedded_pre_processing = true` — the graph already contains the
     specified preprocessing; the client feeds the raw image and MUST NOT repeat it.
  2. `embedded_pre_processing = false` and the client **can** embed preprocessing at
     load time (e.g. OpenVINO PrePostProcessor on a static-shape model) — the
     client builds graph-side preprocessing from the resize/mean/scale
     fields. This is what `model_api` does today for most static image models.
  3. `embedded_pre_processing = false` and the client **cannot** embed (dynamic shapes,
     runtimes without PPP) — the client performs the full chain in host code.

  Cases 2 and 3 MUST produce preprocessing outputs with matching shapes and
  geometry. After resize and before intensity conversion, channel conversion,
  or mean/scale normalization, the maximum per-element absolute difference
  MUST be at most `1.0` input intensity unit. Crop/padding placement and output
  dimensions MUST match exactly. The choice of preprocessing location is a
  client implementation detail, not model metadata.

- **Used by:** **All models.** Models exported with PPP use `true`.
- **Required:** Yes.

### `resize_type`

- **Stage:** Pre
- **Type:** enum string
- **Possible values:**
  - `stretch` — stretch to model size, no aspect preservation.
  - `letterbox_top_left` — scale while preserving the aspect ratio, then add padding to the bottom/right side with
    `pad_value`, keeping the original image at the top-left.
  - `letterbox_centered` — scale while preserving the aspect ratio, then add padding to the sides while keeping
    the original image centered.
  - `center_crop` — scale until the target area is covered, then crop the excess symmetrically to achieve the
    target dimensions, preserves the aspect ratio but loses some original content.

  `RESIZE_TYPES` in `adapters/utils.py` is the authoritative list of modes
  implemented today; `letterbox_top_left` formalizes logic currently hardcoded
  in `YOLOX._resize_image`.

- **Description:** Strategy used to resize the input to the model's spatial size.
- **What it does:** Defines padding/scaling behavior.
- **Used by:** **All image models**, and it must agree with box/mask rescaling.
- **Required:** Yes (needed for coordinate inversion even when preprocessing is
  embedded).

### `input_dtype` / `interpolation_mode` / `pad_value`

- **Stage:** Pre
- **Type:** enum string / enum string / integer
- **Possible values:**
  - `input_dtype`: `u8` (default), `f32`, `u16`, `i16`.
  - `interpolation_mode`: `LINEAR` (default), `CUBIC`, `NEAREST`.
  - `pad_value`: `0..65535` (default `0`; Ultralytics and YOLOX use `114`).
- **Description:** Element type of the image fed to the pipeline, the resize
  interpolation, and the fill value for padded regions.
- **What it does:** Defines preprocessing consistently across clients. For
  graph-side versus host-side resizing, resized pixel values MUST meet the
  maximum absolute difference of `1.0` input intensity unit specified under
  `embedded_pre_processing`. Today some of these settings are hardcoded in
  wrappers (YOLOX pads with `114` in `_resize_image`), which must become metadata.
- **Used by:** **All image models**; `pad_value` matters for every padding
  `resize_type`; `interpolation_mode = CUBIC` for transformer classifiers that
  require it.
- **Required:** Optional (defaults as above).

### `orig_height` / `orig_width`

- **Stage:** Pre / Post
- **Type:** integer
- **Possible values:** positive integers or unset.
- **Description:** the model's spatial input size
  **before** preprocessing was embedded (after embedding, the graph input becomes
  the raw frame size, so this is the only record of the network resolution).
- **What it does:** values are required to remap coordinates
  (`ResizeMetadata.compute(model_width=orig_width, …)`) for boxes and masks when
  preprocessing is embedded.
- **Used by:** **Detection, Instance Segmentation** — any model that maps spatial
  outputs back
- **Required:** when `embedded_pre_processing = true` and outputs are spatial

### `mean_values` / `scale_values` / `input_color_format`

- **Stage:** Pre
- **Type:** list[float] / list[float] / enum string
- **Possible values:**
  - `mean_values`: per-channel floats, in `input_color_format` order.
  - `scale_values`: per-channel floats, in `input_color_format` order.
  - `input_color_format`: `RGB` or `BGR`.
- **Description:** Standard normalization and the channel order expected by the
  model input: `(pixel - mean) / scale`, followed by conversion to
  `input_layout`.
- **What it does:** Brings input into the distribution the model was trained on
  and removes hidden channel-reversal behavior. `input_color_format` declares
  the model input channel order explicitly:
  - `RGB` — the first channel is red, the second green, the third blue.
  - `BGR` — the first channel is blue, the second green, the third red.

  Exporters MUST convert from the decoded image's channel order to the declared
  format before applying `mean_values` and `scale_values`. `mean_values` and
  `scale_values` are interpreted in the same channel order and MUST contain one
  value per input channel. There is no implicit reversal flag or default reversal.
  This transform is applied after `intensity_config` and computes
  `(intensity_output - mean_values) / scale_values` channel by channel.
  Exporters MUST use `intensity_config.mode = scale_to_unit` with
  `intensity_config.max_value = 255` for the common `pixel / 255` conversion.
  `scale_values` is reserved for subsequent per-channel normalization, such as
  dividing centered values by a per-channel standard deviation. If both
  `intensity_config` and `scale_values` are set, both operations are applied in
  that order; exporters MUST NOT encode the same range conversion in both
  places. For example, `scale_to_unit` with `max_value = 255` MUST be paired
  with identity `scale_values = [1,1,1]` when no further per-channel scaling is
  needed. Using `scale_values = [255,255,255]` as well would divide by 255 twice.

- **Used by:** **All RGB or BGR image models.** Ultralytics models use
  `input_color_format = RGB`, `intensity_config.mode = scale_to_unit` with
  `max_value = 255`, and identity `scale_values = [1,1,1]`; models that retain
  the OpenCV BGR convention declare `BGR` explicitly.
- **Required:** `input_color_format` is required for all three-channel image
  models. `mean_values` and `scale_values` are optional only when normalization
  is the identity transform (`mean_values = [0,0,0]`,
  `scale_values = [1,1,1]`) and MUST still be written explicitly when their
  values affect the model input.

### `intensity_config`

- **Stage:** Pre
- **Type:** XML object containing the following scalar child elements:
  - `mode`: enum string; `none` (default), `scale_to_unit`, `window`,
    `percentile`, or `range_scale`.
  - `max_value`: float; maximum used by `scale_to_unit` and
    `range_scale`. Required and positive for `scale_to_unit`; optional for
    `range_scale`.
  - `window_center`: float; center of the input window, required for
    `window`.
  - `window_width`: positive float; width of the input window, required
    for `window`.
  - `percentile_low` / `percentile_high`: floats in
    `0..100`, with low strictly less than high; used by `percentile`, default
    `1.0` / `99.0`.
  - `scale_factor`: float; multiplier used by `range_scale`, default
    `1.0`.
  - `min_value`: float; lower clipping bound used by `range_scale`,
    default `0.0`.
  - `repeat_channels`: boolean; repeat single-channel input to three
    channels, default `false`.
- **Description:** Controls input intensity conversion and optional grayscale
  channel expansion. For example:

  ```xml
  <model_metadata>
    <intensity_config>
      <mode value="window" />
      <window_center value="100" />
      <window_width value="200" />
      <repeat_channels value="true" />
    </intensity_config>
  </model_metadata>
  ```

- **What it does:** When enabled, repeat a single channel three times before
  resize; already three-channel input remains unchanged. Apply the intensity
  transform after resize and before color conversion and mean/scale
  normalization. `scale_to_unit` is the canonical way to express conversion
  from an integer pixel range such as `0..255` to `0..1`; use
  `scale_values` only for any additional per-channel normalization. Convert
  intensity inputs to `f32` before arithmetic in every
  mode except `none`:
  - `none`: leave intensities unchanged.
  - `scale_to_unit`: compute `x / max_value`, without clipping.
  - `window`: let `low = center - width / 2`; compute
    `clip((x - low) / width, 0, 1)`.
  - `percentile`: calculate the low and high percentiles over all values of the
    resized image, using linear interpolation between sorted samples. Compute
    `clip((x - low) / (high - low), 0, 1)`; if the two percentiles are equal,
    return zeros.
  - `range_scale`: multiply by `scale_factor` and clip to
    `min_value` and, when provided, `max_value`. If the
    maximum is provided and differs from the minimum, subtract the minimum and
    divide by `(maximum - minimum)`; otherwise return the clipped value. A
    provided maximum MUST be greater than or equal to the minimum.

  The declared operations must not be repeated when they are embedded in the
  graph. A client that cannot embed a requested operation, such as percentile
  scaling, must perform it on the host instead.

- **Used by:** Image models requiring intensity conversion or single-channel
  expansion, including models trained on higher-bit-depth images.
- **Required:** Optional when no intensity transform or channel expansion is
  needed. When omitted, `mode` is `none` and
  `repeat_channels` is `false`. Mode-specific required values MUST
  be supplied explicitly; other fields may be omitted and use the defaults
  above where specified.

---

## Input / output contract

### `input_roles`

- **Stage:** Infer / Pre
- **Type:** XML object with role-named child elements whose `value` attributes
  contain tensor names. For example:
  `<input_roles><image value="input_tensor" /></input_roles>`.
- **Possible roles:** `image`, `image_info`.
- **Description:** Maps logical input roles to the actual model input tensor names.
- **What it does:** Removes shape-based input sniffing (e.g. "4D tensor = image,
  2D tensor = image_info"). A non-Python client can bind inputs directly by name.
  Roles with non-obvious content carry a qualifier:
  - `image_info` MUST declare its content via `image_info_content` ∈
    {`resized_hw1` (`[[h, w, 1]]` of the **model input**, SSD / MaskRCNN
    segmentoly)}.
- **Used by:** **All models.** Critical for **SSD/MaskRCNN segmentoly**
  (`image_info` content); single-input models still declare the `image` role for
  uniform binding.
- **Required:** Yes.

### `output_roles`

- **Stage:** Infer / Post
- **Type:** XML object with role-named child elements. Each role MAY specify a
  tensor name in its `value` attribute, a zero-based output position in its
  `index` attribute, or both. For example:
  `<output_roles><boxes value="boxes_tensor" /></output_roles>`.
  For an unnamed output:
  `<output_roles><boxes index="0" /></output_roles>`.
- **Possible roles:** `logits`, `boxes`, `class_indices`, `scores`, `masks`, `seg`,
  `saliency_map`, `feature_vector`, `raw_scores`, `predictions` (fused
  box/score/class tensor — Ultralytics, YOLOX), `mask_coefficients` (per-instance
  coefficients carried in Ultralytics segmentation predictions),
  `mask_prototypes` (shared prototype masks for Ultralytics segmentation).
- **Description:** Maps logical output roles to actual model output tensors by
  name and/or position. Positions are zero-based and refer to the model's
  declared output order.
- **What it does:** Removes fragile heuristics such as shape-length branching,
  `startswith("TopK")` filtering, `find_layer_by_name`, and
  `next(iter(outputs.values()))`. Clients MUST resolve a role by tensor name
  when that name is declared and available. If the name is absent from the
  model or does not match an output, clients MUST use the declared `index` as
  fallback when present. If neither a declared name resolves nor a valid
  fallback index is available, the client MUST return an explicit metadata /
  output-binding error; it MUST NOT guess by shape, output order, or select an
  arbitrary output. An out-of-range index is an error. When both attributes are
  present, the index MUST identify the same logical tensor as the name.
  Exporters SHOULD include `index` for every role so unnamed outputs and
  name mismatches have a deterministic fallback. XAI outputs (`saliency_map`,
  `feature_vector`) become declared rather than string-matched.
- **Used by:** **All models.** Essential for multi-output models —
  **Instance Segmentation** (boxes/class_indices/masks), and
  **Detection/Classification/Semantic Segmentation** with optional XAI
  (`saliency_map`, `feature_vector`). Ultralytics instance segmentation uses
  `predictions`, `mask_coefficients`, and `mask_prototypes`; the
  `mask_coefficients` role refers to the coefficient-channel slice of
  `predictions`, not a separate network output. Its `value` and `index` MUST
  identify the same tensor as `predictions`. Example:

  ```xml
  <output_roles>
    <predictions value="output0" index="0" />
    <mask_coefficients value="output0" index="0" />
    <mask_prototypes value="output1" index="1" />
  </output_roles>
  ```

- **Required:** Yes.

### `output_layout`

- **Stage:** Post
- **Type:** XML object with role-named child elements whose `value` attributes
  contain `<dtype>:<shape_grammar>` strings. For example:
  `<output_layout><boxes value="f32:Nx5" /></output_layout>`.
- **Possible values (examples):** `"f32:1x1xNx7"` (SSD single output),
  `"f32:Nx5"` (boxes+score), `"f32:1x(4+C)xN"` (Ultralytics, transposed),
  `"f32:1xNx(5+C)"` (YOLOX), `"f32:1x(4+C+M)xN"` (Ultralytics instance
  segmentation predictions, including `M` mask-coefficient channels),
  `"f32:1xMxHpxWp"` (Ultralytics prototype masks).
- **Description:** Documented dtype and shape grammar for each output role.
- **What it does:** Lets a client validate and index tensors deterministically and
  replaces the shape/precision checks currently scattered in constructors (e.g.
  Ultralytics requires `f32` and rank 3). Symbols `C` (classes) MUST be resolvable
  from `labels`, not inferred from shapes. For
  `ultralytics_segmentation`, `M` MUST match `decoder_constants.mask_channels`.
- **Used by:** **Detection** (every decoder), **Instance Segmentation** (mask
  stacks). Informational for simple single-vector classifiers.
- **Required:** Required for detection / instance segmentation decoders;
  recommended otherwise.

---

## Postprocessing properties

### `activation`

- **Stage:** Post
- **Type:** enum string
- **Possible values:** `softmax`, `sigmoid`, `none`.
- **Description:** Activation applied to raw logits before decoding.
- **What it does:** Converts logits into probabilities (softmax/sigmoid) or
  leaves them untouched (none). The spec must fix the axis and numerical conventions. The value
  MUST be explicit: today `ClassificationModel`
  guesses at runtime with `is_softmaxed(...)` whether the model already applied
  softmax — a generic pipeline MUST NOT guess; exporters write `none` when the
  graph already outputs probabilities.
- **Used by:** **Classification** (softmax multiclass / sigmoid multilabel / none)
  and other tasks whose model outputs require activation. Mask activation that
  is intrinsic to a decoder (such as sigmoid in
  `ultralytics_segmentation`) is defined by that decoder, not by this property.
- **Required:** Yes for score-producing tasks.

### `decoder`

- **Stage:** Post
- **Type:** enum string
- **Possible values:**
  - Classification: `topk`, `multilabel`.
  - Semantic Segmentation: `seg_argmax` (includes per-pixel argmax).
  - Detection: `ssd_boxes` (SSD single / multi / boxes-labels outputs, also used by
    the DETR-based detectors exported as SSD), `yolox` (anchor-free grid × stride
    decode), `ultralytics` (YOLOv5/v8/11 detection, `[1,4+C,N]`, no objectness).
  - Instance segmentation: `maskrcnn_crop`, `detr_fullmask`,
    `ultralytics_segmentation` (Ultralytics YOLO segmentation with per-instance
    mask coefficients and shared prototype masks).
  - Other: `none`.
- **Description:** The named algorithm that turns activated outputs into the result
  structure.
- **What it does:** Selects the task decoding algorithm, which was previously
  selected indirectly by the Python wrapper class (e.g. `SSD` vs `YOLO`,
  `MaskRCNN` vs `DETRInstSeg`). The `seg_argmax` decoder applies argmax across
  the class axis after any required
  activation. `ultralytics_segmentation` decodes detections as in `ultralytics`,
  reads each candidate's `M` coefficients from the trailing channels
  `[4+C, 4+C+M)` of `predictions` (with `C` equal to the class-name list
  length), and associates the coefficients with the corresponding detection through
  confidence filtering and NMS. For each retained detection, it computes the
  weighted sum of the `M` shared prototype masks and applies sigmoid to produce
  its mask. The `ultralytics_box_crop` mask postprocess crops each mask to its
  decoded box, resizes it to the original image with `LINEAR` interpolation,
  then applies `mask_threshold` after resizing. Each value MUST be defined to
  test-vector precision in the spec. These values are **variation
  points inside a single task pipeline**, not separate model implementations: the
  task pipeline implements each named decoder once and selects it from this field;
  it never branches on `model_type`.
- **Normative decoder definitions:**
  - `ssd_boxes`: for the single-output SSD form, each row has seven values in
    this exact order:
    `[image_id, class_index, confidence, x_min, y_min, x_max, y_max]`.
    `image_id` is ignored for single-image inference. Coordinates are
    normalized to model-input width/height (`box_format = xyxy_norm`). Return
    `class_index`, `confidence`, and the four coordinates as the detection;
    apply the declared confidence filtering, coordinate conversion, clipping,
    and NMS. For the boxes-plus-score form, each row is
    `[x_min, y_min, x_max, y_max, confidence]`; coordinates are pixel values
    relative to model input before normalization. The separate-output form
    uses the `boxes`, `scores`, and `class_indices` roles and preserves their
    row alignment. No implicit column inference is allowed.
  - `yolox`: input is a `predictions` tensor of shape `[1,N,5+C]`; each row
    contains `[center_x, center_y, width, height, object_probability,
class_probability_0, ..., class_probability_(C-1)]`. The values at
    positions 4 onward MUST already be probabilities. The model graph MUST
    apply sigmoid to YOLOX objectness and class logits before exporting these
    values, so both probability fields are in `[0,1]`; the client MUST NOT
    apply sigmoid again. For each row, first discard it if
    `object_probability <= confidence_threshold`. Multiply each remaining
    class probability by the row's object probability, retain each
    `(row, class)` pair whose resulting score is strictly greater than
    `confidence_threshold`, and emit one candidate per retained pair with
    that class index and score. Decode the box center and size using
    `decoder_constants.strides`: for each stride `s`, construct the grid in
    row-major order (`y` outer, `x` inner) with
    `x = 0..input_width/s-1`, `y = 0..input_height/s-1`; concatenate grids
    and stride values in the declared stride order. Then
    `center = (raw_xy + grid_xy) * s`,
    `size = exp(raw_wh) * s`; convert center-size to `xyxy`, divide all
    coordinates by the letterbox resize scale, clip to original image bounds,
    and apply NMS using class indices and the configured NMS properties.
    The number/order of rows MUST match the concatenated grid and stride list.
  - `maskrcnn_crop`: the `auto` value for
    `decoder_constants.expand_box_scale` is derived from the unpadded square
    raw-mask side length `M` as `(M + 2) / M`. Equivalently, after adding the
    two-pixel zero border (one pixel on every side), it is
    `padded_mask_size / (padded_mask_size - 2)`. Expand the box about its
    center by this scale before resizing and placing the mask.
  - `ultralytics_segmentation`: the model's `predictions` and prototype
    outputs MUST use the layouts and `mask_channels` declared above. Each
    candidate's first four values are center-x, center-y, width, and height;
    the next `C` values are class probabilities; the trailing `M` values are
    mask coefficients. Prototype output is `[1,M,Hp,Wp]`. Filter/NMS
    candidates by the detection scores while preserving coefficient-row
    alignment. For a retained candidate, compute the mask logits as the
    coefficient-weighted sum over the `M` prototype planes, apply sigmoid,
    then perform the declared mask crop/resize and threshold.
- **Decoder ownership:** Each `decoder` value names a normative algorithm
  implemented by the inference library's generic task pipeline, not by a
  model-specific branch. Model exporters MUST provide the outputs, roles,
  layouts, constants, and activation state required by that algorithm.
  Export-time graph transformations that produce those specified inputs (for
  example, YOLOX sigmoid probabilities) are allowed and MUST be declared by
  the metadata. Exporters MUST NOT rely on undocumented, model-specific
  postprocessing hidden in the graph as a substitute for a decoder. `none`
  means the model already emits the task's final raw output schema documented
  elsewhere in this contract; it does not authorize an arbitrary output
  format.
- **Implementation requirement:** A library claiming support for a task MUST
  implement every decoder value for that task that it advertises as supported.
  Decoders are not code supplied by model exporters and MUST NOT be implemented
  through `model_type`-specific branches. Exporters may bake explicitly
  declared preprocessing or activation operations into the graph, but must
  still emit the output layout required by the selected decoder.
- **Adding a decoder value:** A new value MUST NOT be introduced by an
  exporter or client privately. A proposal MUST define its task, roles and
  tensor layouts, complete algorithm and numerical conventions, required
  metadata/defaults, and conformance vectors. It is added to this specification
  and XML Schema with a minor schema-version increment; only then may exporters
  emit it. Before advertising support, each library MUST implement it and pass
  its conformance vectors. A library MUST reject an unknown or unsupported
  decoder with an explicit unsupported-contract error before inference. It MUST
  NOT silently fall back to another decoder, infer behavior from model identity,
  or guess from tensor shapes.
- **Used by:** **All models**, and it is the field that disambiguates same-`task`
  variants: SSD vs the YOLO-family detection decoders; MaskRCNN vs DETRInstSeg
  vs Ultralytics instance segmentation.
  Classification variants use `topk`/`multilabel`.
- **Required:** Yes.

### `box_format`

- **Stage:** Post
- **Type:** enum string
- **Possible values:** `xyxy_norm`, `xyxy_pixel`, `cxcywh_pixel`. `_norm` =
  normalized to model input size, `_pixel` = model-input pixels.
- **Description:** Encoding of bounding boxes in the raw output.
- **What it does:** Tells the decoder how to interpret and convert box coordinates
  to ordered corners in the original image coordinate system, applying clipping
  and configured duplicate removal.
- **Used by:** **Detection** and **Instance Segmentation** — any model emitting
  boxes: SSD (`xyxy_norm`), Ultralytics/YOLOX (`cxcywh_pixel`),
  MaskRCNN/DETRInstSeg (`xyxy_pixel`).
- **Required:** Required for detection / instance segmentation.

### `label_shift`

- **Stage:** Post
- **Type:** integer
- **Possible values:** `0`, `1` (typically).
- **Description:** Constant added to raw class indices to obtain final label ids.
- **What it does:** Aligns model output indices with the label list. Currently the
  hidden `_labels_shift` (1 for MaskRCNN / DETRInstSeg). The shifted index is used
  for **both** `labels` and `label_names`.
- **Used by:** **MaskRCNN**, **DETRInstSeg** (`1`, background at index 0); all
  other models use `0`.
- **Required:** Optional (defaults to `0`).

### `mask_postprocess`

- **Stage:** Post
- **Type:** enum string
- **Possible values:** `box_crop`, `full_image`, `ultralytics_box_crop`.
- **Description:** How a decoded instance mask is converted into a binary result mask.
- **What it does:**
  - `box_crop` — crop and resize a small per-box mask to the expanded bounding-box
    dimensions, using bilinear (`LINEAR`) interpolation on a `float32` mask. Threshold
    the resized mask **after resizing** with `mask_threshold` (baseline `0.5`), then
    place the binary result into the original-image canvas.
  - `full_image` — resize a full-image mask to `H × W` of the original image using
    bilinear (`LINEAR`) interpolation on a `float32` mask. Threshold the resized mask
    **after resizing** with `mask_threshold` (baseline `0.5`).
  - `ultralytics_box_crop` — use the Ultralytics prototype-mask decoder:
    combine prototype masks with each detection's coefficients, apply sigmoid,
    crop to the decoded box, resize to the original image using the
    decoder-defined interpolation, and threshold after resizing.

  Values in the range `(0,1)` are not retained in result masks: every active
  postprocessing mode produces `u8{0,1}` masks. Interpolation is always `LINEAR` for
  the float mask; thresholding is not performed before resizing, because doing so
  would change interpolation artifacts and boundary placement.

- **Used by:** **MaskRCNN** (`box_crop`), **DETRInstSeg** (`full_image`), and
  **Ultralytics instance segmentation** (`ultralytics_box_crop`). Not applicable
  to detection or semantic segmentation.
- **Required:** Required for instance segmentation.

### `nms` and NMS parameters

- **Stage:** Post
- **Type:** boolean + numeric group
- **Properties:**
  - `nms_execute` (bool) — whether to run NMS.
  - `iou_threshold` (float, default `0.5`) — IoU cutoff.
  - `agnostic_nms` (bool) — treat all classes as one.
  - `nms_max_predictions` (int, default `200`, `0` = unlimited).
  - `nms_include_boundaries` (bool, default `false`) — compute box area/IoU with
    the `+1` pixel convention (YOLOX).
- **Description:** Non-maximum suppression configuration.
- **What it does:** Removes overlapping duplicate detections/instances. Exactly one
  NMS pass is applied by the pipeline. Values in the model file are defaults;
  a caller-supplied runtime override MUST take precedence. If neither a runtime
  override nor a model-file value is supplied, use the documented default.
- **Used by:** **SSD / YOLO family Detection** and **Instance Segmentation**
  (MaskRCNN/DETRInstSeg). Irrelevant to classification and semantic segmentation.
- **Required:** Optional (detection/instance seg only).

### Threshold parameters

- **Stage:** Post
- **Type:** float
- **Properties:**
  - `confidence_threshold` (default `0.5`) — filter low-confidence predictions
    (detection, instance seg, multilabel classification).
  - `soft_threshold` (default `-inf`) — per-pixel confidence for semantic segmentation.
  - `mask_threshold` (default `0.5`) — binarization cutoff for decoded masks.
- **Description:** Confidence cutoffs applied during decoding.
- **What it does:** Controls which predictions/pixels survive into the result.
  Values in the model file are defaults; a caller-supplied runtime override MUST
  take precedence. If neither a runtime override nor a model-file value is
  supplied, use the documented default.
- **Used by:** `confidence_threshold` → **Detection, Instance Seg,
  multilabel Classification**; `soft_threshold` → **Semantic Segmentation**;
  `mask_threshold` → **Instance Seg**. Each task uses only the thresholds relevant
  to its decoder.
- **Required:** Optional; depends on `task`.

### Task-specific output options

- **Stage:** Post / Output
- **Type:** per-task parameter group (already present in `ParameterRegistry`;
  listed here so external clients implement them).
- **Properties:**
  - **Classification:** `topk` (int ≥ 1, default `1`) — number of labels returned
    by `topk`; `output_raw_scores` (bool) — fill `raw_scores` with the full
    activated vector.
  - **Semantic Segmentation:** `return_soft_prediction` (bool, default `true`) — fill
    `soft_prediction`.
  - **Instance segmentation:** `postprocess_semantic_masks` (bool, default
    `true`) — controls whether the `mask_postprocess` algorithm is applied;
    `false` bypasses its crop/resize/threshold operations and returns the
    decoder-produced per-instance masks at their native dimensions. Decoder
    operations still apply (for example, Ultralytics coefficient combination
    and sigmoid). `mask_postprocess` selects the algorithm used when this option
    is `true`; it is not an enable/disable switch. There is no
    `mask_postprocess="none"` value, avoiding a duplicate way to disable the
    same processing.
- **Description:** Switches that change _which_ result fields are produced or how
  they are resolved, without changing the decoder algorithm.
- **What it does:** Lets one task pipeline serve all output variants of a task.
- **Used by:** as listed per task.
- **Required:** Optional (defaults as listed).

### `decoder_constants`

- **Stage:** Post
- **Type:** Closed XML object. Only the child elements and scalar types defined
  below are valid; unknown children MUST be rejected.
- **Description:** Carries the explicit decoder parameters needed to interpret
  model outputs. Class count comes from `labels`; thresholds, NMS settings, and
  `mask_threshold` are defined in their own properties and MUST NOT be duplicated
  here.
- **Per-decoder contents:** The listed child is required for that decoder; every
  decoder listed as having no constants MUST omit `decoder_constants`.

  | Decoder                                                                   | Required constants                                                                                                   |
  | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
  | `topk`, `multilabel`, `ssd_boxes`, `ultralytics`, `detr_fullmask`, `none` | None                                                                                                                 |
  | `seg_argmax`                                                              | `blur_strength`: integer `-1` or positive integer; `-1` disables blur.                                               |
  | `yolox`                                                                   | `strides`: exactly three entries, in order `[8, 16, 32]`. These are the grid strides used to decode prediction rows. |
  | `maskrcnn_crop`                                                           | `expand_box_scale`: positive decimal or the string `auto`; `auto` is `(M + 2) / M` for raw-mask side length `M`.     |
  | `ultralytics_segmentation`                                                | `mask_channels`: positive integer `M`, matching the coefficient count and prototype-channel count.                   |

- **XML examples:**

  ```xml
  <decoder_constants>
    <blur_strength value="-1" />
  </decoder_constants>

  <decoder_constants>
    <strides>
      <item0 value="8" />
      <item1 value="16" />
      <item2 value="32" />
    </strides>
  </decoder_constants>

  <decoder_constants>
    <expand_box_scale value="auto" />
  </decoder_constants>

  <decoder_constants>
    <mask_channels value="32" />
  </decoder_constants>
  ```

- **Schema types:** The following closed XSD type definition is normative for
  the `decoder_constants` element. It rejects unknown constant names and
  validates the value type and YOLOX stride list shape. The per-decoder
  required/forbidden-child rules in the table above are additional semantic
  constraints that validators MUST enforce together with this XSD.

  ```xml
  <xs:simpleType name="PositiveDecimal">
    <xs:restriction base="xs:decimal">
      <xs:minExclusive value="0" />
    </xs:restriction>
  </xs:simpleType>
  <xs:simpleType name="ExpandBoxScaleValue">
    <xs:union memberTypes="PositiveDecimal">
      <xs:simpleType>
        <xs:restriction base="xs:string">
          <xs:enumeration value="auto" />
        </xs:restriction>
      </xs:simpleType>
    </xs:union>
  </xs:simpleType>
  <xs:simpleType name="BlurStrengthValue">
    <xs:union memberTypes="xs:positiveInteger">
      <xs:simpleType>
        <xs:restriction base="xs:integer">
          <xs:enumeration value="-1" />
        </xs:restriction>
      </xs:simpleType>
    </xs:union>
  </xs:simpleType>
  <xs:simpleType name="Stride8">
    <xs:restriction base="xs:positiveInteger">
      <xs:enumeration value="8" />
    </xs:restriction>
  </xs:simpleType>
  <xs:simpleType name="Stride16">
    <xs:restriction base="xs:positiveInteger">
      <xs:enumeration value="16" />
    </xs:restriction>
  </xs:simpleType>
  <xs:simpleType name="Stride32">
    <xs:restriction base="xs:positiveInteger">
      <xs:enumeration value="32" />
    </xs:restriction>
  </xs:simpleType>
  <xs:complexType name="DecoderConstantsType">
    <xs:all>
      <xs:element name="blur_strength" minOccurs="0">
        <xs:complexType>
          <xs:attribute name="value" type="BlurStrengthValue" use="required" />
        </xs:complexType>
      </xs:element>
      <xs:element name="expand_box_scale" minOccurs="0">
        <xs:complexType>
          <xs:attribute name="value" type="ExpandBoxScaleValue" use="required" />
        </xs:complexType>
      </xs:element>
      <xs:element name="mask_channels" minOccurs="0">
        <xs:complexType>
          <xs:attribute name="value" type="xs:positiveInteger" use="required" />
        </xs:complexType>
      </xs:element>
      <xs:element name="strides" minOccurs="0">
        <xs:complexType>
          <xs:sequence>
            <xs:element name="item0">
              <xs:complexType>
                <xs:attribute name="value" type="Stride8" use="required" />
              </xs:complexType>
            </xs:element>
            <xs:element name="item1">
              <xs:complexType>
                <xs:attribute name="value" type="Stride16" use="required" />
              </xs:complexType>
            </xs:element>
            <xs:element name="item2">
              <xs:complexType>
                <xs:attribute name="value" type="Stride32" use="required" />
              </xs:complexType>
            </xs:element>
          </xs:sequence>
        </xs:complexType>
      </xs:element>
    </xs:all>
  </xs:complexType>
  <xs:element name="decoder_constants" type="DecoderConstantsType" />
  ```

- **Required:** Required exactly when required by the selected decoder in the
  table above; otherwise it MUST be absent.

> **YOLO family — values to capture at export.** All models are re-exported to
> carry the new metadata, so re-export itself is not YOLO-specific. What _is_
> specific is where these wrappers get their parameters today:
>
> - `YOLOX`: strides `[8, 16, 32]` and grids built from the input size. The
>   supported decoder requires exactly these strides in this order.
>
> A metadata-only detection pipeline **cannot** perform this introspection, so
> stride values MUST be present in `decoder_constants` (and output order in
> `output_roles`). Ultralytics detection (v5/8/11) needs only `labels` and
> `output_layout`; Ultralytics instance segmentation additionally declares
> `mask_channels` and the `mask_coefficients` / `mask_prototypes` roles.
> YOLOX exports MUST provide objectness and class probabilities (already passed
> through sigmoid in the model graph); the client multiplies those probabilities
> as specified under [`decoder`](#decoder).

---

## Output description

### Result types (not metadata)

The result type and programming-language representation are **not** metadata.
Each task has a set of semantic output fields, but a client MAY map those fields
to its own classes, structs, arrays, and numeric types:

- **Model API** currently uses one result class per pipeline.
- **Other clients** implement the semantic contract in
  [Result field semantics](#result-field-semantics) below using representations
  appropriate to their language and API.

The output category follows from metadata that is already present:

| Selected by                    | Output category               |
| ------------------------------ | ----------------------------- |
| `task = classification`        | Classification outputs        |
| `task = semantic_segmentation` | Semantic segmentation outputs |
| `task = detection`             | Detection outputs             |
| `task = instance_segmentation` | Instance segmentation outputs |

Optional fields inside a result type are controlled by other metadata
(e.g. `return_soft_prediction`, `output_raw_scores`, XAI `output_roles`) and are
omitted or empty when not produced; the task's semantic output fields do not
change.

### Result field semantics

The following meanings and relationships are normative; names in code and
numeric storage types are implementation choices. `N` is the number of retained
detections/instances, `H`/`W` are original image dimensions, and `C` is the
number of classes. Optional fields may be omitted or empty when not produced.

#### Classification

- `top_labels` — predictions ranked according to the selected classification
  decoder; each entry has a class `id`, its `name` when available, and a
  confidence `score` in `[0,1]`.
- `saliency_map` (optional) — per-class XAI activation maps.
- `feature_vector` (optional) — penultimate model features.
- `raw_scores` (optional) — the full activated score vector when
  `output_raw_scores` is enabled; values follow the declared `activation`.

#### Semantic segmentation

- `result_image` — a hard per-pixel class index produced by argmax.
- `soft_prediction` (optional) — per-class probabilities or a single-channel
  confidence map, when `return_soft_prediction` is enabled.
- `saliency_map` (optional) — activation map.
- `feature_vector` (optional) — model features.

Disabling `return_soft_prediction` only omits that field; it does not require
clients to use a particular result class or array type.

#### Detection

- `bboxes` — one box per retained detection, represented by ordered
  `(x_min, y_min, x_max, y_max)` corners in the original image coordinate
  system, after configured duplicate removal (NMS). Coordinates are clipped to
  image bounds and are continuous values; the contract does not require integer
  rounding or a particular numeric type.
- `labels` — final class indices after `label_shift`.
- `scores` — confidence for each box, in `[0,1]`.
- `label_names` (optional) — resolved class names corresponding to `labels`;
  empty or omitted when names are unavailable.
- `saliency_map` (optional) — per-class XAI activation maps.
- `feature_vector` (optional) — model features.

#### Instance segmentation

- `bboxes`, `labels`, `scores`, and `label_names` have the same meanings as for
  detection, with one aligned entry per retained instance.
- `masks` — one mask associated with each retained instance. When
  `postprocess_semantic_masks` is true, masks are cropped/resized/thresholded
  according to `mask_postprocess` and cover the original image; these masks are
  binary. Otherwise, masks are the decoder-produced per-instance masks before
  those crop/resize/threshold operations, with dimensions and numeric values as
  defined by the decoder.
- `saliency_map` (optional) — per-class aggregated activation maps.
- `feature_vector` (optional) — model features.

### `labels`

- **Stage:** Post / Output
- **Type:** list[string]
- **Possible values:** ordered list of class names.
- **Description:** The class vocabulary used to turn predicted indices into names.
- **What it does:** Every decoder maps a final class index (after
  [`label_shift`](#label_shift)) to `labels[index]` to fill `label_names` /
  `Label.name` / `pred_label`. Normative rules:
  - **Index base.** `labels[i]` is the name of final index `i`. For decoders with
    `label_shift = 1`, `labels[0]` is the background / ignored class.
  - **Complete class list.** Exporters MUST provide the complete ordered class
    list, including any `"other"`, background, or ignored class that occupies a
    model output index. Clients MUST NOT add labels or infer a missing class
    from tensor dimensions. If the declared labels cannot account for all
    output class indices required by the selected decoder, the client MUST
    return an explicit metadata/model-contract error rather than guess.
  - **Missing labels.** Names are empty strings; indices are still returned.
- **Used by:** **All models that output classes** — Classification,
  Semantic Segmentation (contour labels), Detection, Instance Segmentation.
- **Required:** Required whenever names are expected in the result; strongly
  recommended for all class-producing models.

---

## Per-model mapping table

| Property                  | Classification                          | Semantic Segmentation    | SSD / Detection                                 | MaskRCNN                                               | DETRInstSeg                              | Ultralytics YOLO Seg                          |
| ------------------------- | --------------------------------------- | ------------------------ | ----------------------------------------------- | ------------------------------------------------------ | ---------------------------------------- | --------------------------------------------- |
| `task`                    | classification                          | semantic_segmentation    | detection                                       | instance_segmentation                                  | instance_segmentation                    | instance_segmentation                         |
| output category           | classification                          | semantic segmentation    | detection                                       | instance segmentation                                  | instance segmentation                    | instance segmentation                         |
| `labels`                  | complete class list                     | complete class list      | complete class list                             | background + classes                                   | background + classes                     | complete class list                           |
| `input_layout`            | NCHW/NHWC                               | NCHW/NHWC                | NCHW/NHWC                                       | NCHW/NHWC                                              | NCHW/NHWC                                | NCHW/NHWC                                     |
| `input_roles`             | image                                   | image                    | image (+`image_info`=`resized_hw1` opt.)        | image (+`image_info`=`resized_hw1` if segmentoly)      | image                                    | image                                         |
| `output_roles`            | logits (+saliency, feature, raw_scores) | seg (+feature_vector)    | boxes/class_indices/scores (+saliency, feature) | boxes/class_indices/masks (+scores, saliency, feature) | boxes/class_indices/masks                | predictions/mask_coefficients/mask_prototypes |
| `embedded_pre_processing` | per export                              | per export               | per export                                      | per export                                             | per export                               | per export                                    |
| `resize_type`             | stretch                                 | stretch                  | stretch / letterbox_top_left                    | letterbox_top_left                                     | letterbox_top_left                       | letterbox_centered                            |
| `activation`              | softmax / sigmoid / none (explicit)     | none                     | none (decoded in graph)                         | —                                                      | —                                        | none                                          |
| `decoder`                 | topk / multilabel                       | seg_argmax               | ssd_boxes                                       | maskrcnn_crop                                          | detr_fullmask                            | ultralytics_segmentation                      |
| `box_format`              | —                                       | —                        | xyxy_norm                                       | xyxy_pixel                                             | xyxy_pixel                               | cxcywh_pixel                                  |
| `label_shift`             | 0                                       | 0                        | 0                                               | **1**                                                  | **1**                                    | 0                                             |
| `mask_postprocess`        | —                                       | —                        | —                                               | box_crop                                               | full_image                               | ultralytics_box_crop                          |
| `nms`                     | —                                       | —                        | configurable                                    | configurable                                           | configurable                             | configurable                                  |
| thresholds                | `confidence_threshold` (multilabel)     | `soft_threshold`         | `confidence_threshold`                          | `confidence_threshold`, `mask_threshold`               | `confidence_threshold`, `mask_threshold` | `confidence_threshold`, `mask_threshold`      |
| task options              | `topk`, `output_raw_scores`             | `return_soft_prediction` | —                                               | `postprocess_semantic_masks`                           | `postprocess_semantic_masks`             | `postprocess_semantic_masks`                  |
| `decoder_constants`       | —                                       | `blur_strength`          | —                                               | `expand_box_scale`                                     | —                                        | `mask_channels`                               |

### Additional wrappers

Wrappers not shown above, listed by the fields where they differ from their
task's column.

| Property                                                   | YOLOX                                        | YOLOv5 / v8 / 11 (Ultralytics) detection              | YOLOv5 / v8 / 11 (Ultralytics) segmentation                                                      |
| ---------------------------------------------------------- | -------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `task`                                                     | detection                                    | detection                                             | instance_segmentation                                                                            |
| `decoder`                                                  | `yolox`                                      | `ultralytics`                                         | `ultralytics_segmentation`                                                                       |
| `input_roles`                                              | image                                        | image                                                 | image                                                                                            |
| `output_roles`                                             | `predictions`                                | `predictions`                                         | `predictions`, `mask_coefficients` (alias of `predictions`), `mask_prototypes`                   |
| `output_layout`                                            | `f32:1xNx(5+C)`                              | `f32:1x(4+C)xN`                                       | predictions: `f32:1x(4+C+M)xN`; coefficients: trailing `M` channels; prototypes: `f32:1xMxHpxWp` |
| `resize_type`                                              | letterbox_top_left                           | letterbox_centered                                    | letterbox_centered                                                                               |
| `pad_value` / `interpolation_mode`                         | 114 / LINEAR                                 | 114 / LINEAR                                          | 114 / LINEAR                                                                                     |
| `intensity_config` / `scale_values` / `input_color_format` | per-model                                    | `scale_to_unit` (`max_value=255`) / `[1,1,1]` / `RGB` | `scale_to_unit` (`max_value=255`) / `[1,1,1]` / `RGB`                                            |
| `activation`                                               | none                                         | none                                                  | none                                                                                             |
| `box_format`                                               | `cxcywh_pixel`                               | `cxcywh_pixel`                                        | `cxcywh_pixel`                                                                                   |
| `label_shift`                                              | 0                                            | 0                                                     | 0                                                                                                |
| `mask_postprocess`                                         | —                                            | —                                                     | `ultralytics_box_crop`                                                                           |
| `nms`                                                      | agnostic, `nms_include_boundaries`, IoU 0.65 | per-class, IoU 0.7, max 30000                         | configurable                                                                                     |
| `confidence_threshold`                                     | 0.5                                          | 0.25                                                  | per export                                                                                       |
| `decoder_constants`                                        | `strides` `[8,16,32]`                        | —                                                     | `mask_channels`                                                                                  |
| output category                                            | detection                                    | detection                                             | instance segmentation                                                                            |

### Key observations

- **`label_shift`** is `1` only for instance-segmentation decoders that reserve a
  background index (`MaskRCNN`, `DETRInstSeg`) — today encoded as `_labels_shift`.
- **`mask_postprocess`** is the main difference between the two
  instance-segmentation decoders (`box_crop` / `full_image`).
- **Preprocessing location is a client choice**, not model metadata: only models
  with `embedded_pre_processing = true` have it baked in; for the rest a client either
  builds graph PPP at load time or runs host-side code. Both paths MUST meet the
  geometry and `1.0` input-intensity-unit tolerance defined under
  `embedded_pre_processing`.
- **`decoder_constants`** is where the currently-invisible Python constants live;
  without externalizing these, a non-shared-codebase client cannot reproduce mask
  or YOLO-family outputs.
- **One generic pipeline per task.** Every task pipeline selects behavior from
  metadata only; the task's own algorithms (box decode, mask expansion) live inside
  the pipeline, never behind a `model_type` branch.
- **YOLO family needs introspected values captured.** All models are re-exported
  with the new metadata regardless; `YOLOX` additionally needs its currently
  introspected or hardcoded parameters captured as explicit `decoder_constants`
  (see the callout under [`decoder_constants`](#decoder_constants)).

---

## Governance notes for external clients

- **Publish the schema as a standalone artifact** (XML Schema (XSD) + prose spec),
  versioned independently of the Python package, so a C++/Rust/JS team can validate
  `model_metadata` without any Python dependency. The artifact also includes the
  [Result field semantics](#result-field-semantics), which clients use to
  implement their own result representations (result types are not part of
  `model_metadata`).
- **Ship conformance test vectors** — `(input, metadata, expected result)` tuples
  per `task` and per `decoder` value — so any implementation can prove parity with
  the Python reference. This replaces "read the Python to understand the pipeline".
  > To be delivered as a separate artifact, versioned independently of the Python package.
- **Capability negotiation without a profile.** A client advertises the set of
  `task`s it supports and, within each, the `decoder` / `mask_postprocess`
  values it implements. If a model requires an unsupported combination,
  the client fails cleanly. `task` + explicit fields are authoritative; there is no
  `pipeline_profile`.
- **Keep the old metadata contract for backward compatibility.** The existing
  `model_api` continues to use the old contract. The new library uses only the
  new contract; it MUST NOT derive new-contract fields from `model_type` or
  otherwise fall back to the old contract.
- **Unknown-field policy:** clients MUST ignore unknown keys within a major version
  (forward compatibility) but MUST reject unknown enum _values_ in known fields
  (safety).
- **Feasibility.** All models are re-exported to carry this metadata. With these
  fields a generic per-task pipeline reproduces every model with no per-model
  branches. The decoder needing extra attention during export is the YOLO family
  (`YOLOX`), whose currently introspected or hardcoded parameters must be captured
  as explicit `decoder_constants`; Ultralytics instance segmentation additionally
  requires its mask-channel count and prototype/coefficients output roles.
  Other decoders (Ultralytics detection, SSD, MaskRCNN, DETR-Seg, Classification,
  Segmentation) carry their config directly.
- **ONNX and other runtimes.** Which decoders a runtime supports is part of the
  client's capability declaration, not an allow-list in the model loader (today
  `Model.__init__` restricts `ONNXRuntimeAdapter` to a fixed set of wrappers).
