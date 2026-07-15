# Model Card: FruitDiseaseNet

## Summary

FruitDiseaseNet is a custom residual squeeze-and-excitation attention CNN
trained completely from scratch. It performs single-label classification of a
complete fruit image into one of 14 fruit-condition classes covering apples,
mangoes, and oranges.

The deployment package contains the complete Keras model, including its
architecture, learned weights, rescaling, and dataset-standardization layers.

| Item | Value |
|---|---|
| Model name | `FruitDiseaseNet` |
| Task | 14-class full-image classification |
| Input | `224 x 224 x 3` RGB, float32 values in `0-255` |
| Output | 14 softmax probabilities |
| Training initialization | Random initialization, no pretrained backbone |
| Architecture family | Residual CNN with SE channel attention |
| Saved Keras version | 3.13.2 |
| Model size | 34,611,822 bytes, about 33.0 MiB |
| Model SHA-256 | `671835a396bc7edf9544495d12264b1fc1f2844429947053167368c6ff66a25d` |

## Output classes and order

The order below is part of the model contract and must not be changed:

1. `bacterial_mango`
2. `black_spoted_apple`
3. `black_spotted_orange`
4. `diseased_affected_orange`
5. `fresh_apple`
6. `fresh_mango`
7. `fresh_orange`
8. `fungal_mango`
9. `green_orange`
10. `rotten_apple`
11. `rotten_mango`
12. `rotten_orange`
13. `scab_apple`
14. `scab_mango`

`black_spoted_apple` contains the original training-label typo. It remains in
the internal mapping to avoid changing class indices. The UI uses a corrected
display name.

## Evaluation reported for this checkpoint

The supplied experiment output reported these results on a cleaned test split
of 4,151 images:

| Metric | Result |
|---|---:|
| Accuracy | 0.990605 |
| Macro precision | 0.990772 |
| Macro recall | 0.990645 |
| Macro F1 | 0.990645 |
| Weighted F1 | 0.990613 |
| Top-3 accuracy | 1.000000 |
| Test cross-entropy loss | 0.029502 |
| Misclassified test images | 39 of 4,151 |

The validation evaluation reported accuracy `0.992773`, loss `0.017987`, and
top-three accuracy `1.000000`.

These values describe one dataset split. They are not guaranteed performance on
new field images.

## Known error pattern

The largest visible confusion is between `bacterial_mango` and `scab_mango`.
The test confusion matrix showed:

- 7 bacterial-mango images predicted as scab mango; and
- 19 scab-mango images predicted as bacterial mango.

Those 26 cases account for two thirds of the 39 test errors. Some incorrect
predictions also had high softmax values. For that reason, the app recommends
manual review whenever these labels form the top two results, even if the first
probability appears high. It also flags any top prediction below 80%.

## Intended uses

- final-year-project demonstration and evaluation;
- learning about custom CNNs, residual paths, and SE attention;
- controlled testing on apple, mango, and orange images;
- comparison with transfer-learning baselines; and
- prototyping a field-data collection workflow.

## Out-of-scope uses

- a substitute for a plant pathologist or agricultural extension professional;
- treatment, pesticide, food-safety, commercial grading, or disposal decisions;
- classification of fruits or conditions not represented by the 14 labels;
- exact lesion localization, bounding-box detection, or segmentation; and
- unattended automated decisions with financial or safety consequences.

## Data and leakage considerations

The original folders contained byte-identical images across train and test
splits. SHA-256 duplicate checking found 2,507 duplicate groups and 4,589 files
in cross-split duplicate relationships. Training was therefore performed using
a rebuilt clean unique split, and the reported evaluation uses that clean test
folder.

Exact hashing does not detect every resized, recompressed, cropped, or augmented
near-duplicate. If several images came from the same original fruit or capture
session, they should also be grouped before splitting. A rigorous final report
should document source groups and repeat evaluation on newly collected field
photographs.

## Preprocessing contract

The application performs:

1. EXIF orientation correction;
2. conversion to RGB;
3. resize to `224 x 224` with Lanczos interpolation; and
4. conversion to a float32 batch while preserving values in `0-255`.

The Keras model then applies its embedded `rescale_to_0_1` and
`dataset_standardization` layers. External `/255` normalization would be a bug.
Training augmentation is present in the graph but is disabled by
`training=False` during inference.

## Explainability

The deployment uses Grad-CAM at `stage4_block2_out`. The overlay can help a
reviewer check whether the network focused on the fruit surface, but it does not
prove causal or biologically valid reasoning. It is not a disease mask.

## Expected limitations

- Domain shift from studio images to farms, markets, mobile phones, and varied
  lighting can reduce accuracy.
- Backgrounds, fruit variety, ripeness, camera processing, and multiple fruits
  may create shortcuts or ambiguity.
- Similar mango symptoms can be confused.
- Softmax probabilities are not calibrated certainty estimates.
- Unknown fruits and unknown diseases are forced into one of the 14 known
  classes because there is no out-of-distribution class.
- A single frame may hide symptoms that appear on another side of the fruit.

## Recommended next evaluation

1. Collect a separate, provenance-tracked field test set from new locations and
   devices.
2. Keep all photographs of the same fruit in one split.
3. Ask a qualified domain expert to review labels and ambiguous cases.
4. Report per-class recall, confidence calibration, and results by device,
   lighting, and location.
5. Compare against a transfer-learning baseline under the same clean split.
6. Add an unknown or manual-review pathway before operational deployment.

## Deployment safeguards in this package

- verifies checkpoint SHA-256 before loading;
- validates model name, input shape, output count, and critical layer names;
- loads the complete checkpoint with `compile=False` and `safe_mode=True`;
- serializes model inference across concurrent Streamlit and WebRTC threads;
- keeps exact class order in a dedicated configuration file;
- flags the main known confusion pair and low-confidence outputs;
- saves matching images, predictions, explanations, and timestamps; and
- describes saved-data privacy and retention responsibilities.
