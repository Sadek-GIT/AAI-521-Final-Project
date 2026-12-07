# Webcam Gaze Estimation With DINOv3

This project predicts where on a laptop screen a person is looking, from one webcam frame of their face. It fine-tunes a DINOv3 ViT-S/16 vision transformer with a small transformer decoder head on the MPIIFaceGaze dataset. Everything is in one Jupyter notebook, `gaze_pipeline.ipynb`: face cropping, augmentation, training, evaluation, speed tests and figures.

Emmanuel Sadek · AAI-521 Applied Computer Vision for AI · University of San Diego

## Results

The model is scored on people it never trained on. p14 is the validation person, used only to pick the epoch, and p13 is the test person.

| Measure | Validation (p14) | Test (p13) |
| --- | --- | --- |
| Mean error | 1.98 cm | 2.67 cm |
| Median error | 1.70 cm | 2.44 cm |
| Predictions within 5% of the screen | 25.6% | 14.8% |
| Predictions within 10% of the screen | 67.7% | 42.5% |

The final report compares these errors with the best model of the dataset's authors, which averaged 4.20 cm over 15 people (Zhang et al., 2017).

Inference speed per face crop, timed in batches of 32 with float32 math:

| Hardware | Time per crop | Crops per second |
| --- | --- | --- |
| NVIDIA RTX 3090 | 1.26 ms | 794 |
| One CPU thread | 124.5 ms | 8 |

The project's target was at least 5 frames per second on one CPU core.

## Requirements

- Linux with an NVIDIA GPU. The run above used one RTX 3090 and took about 44 minutes. The speed-test cell also needs a CUDA GPU.
- Python 3. The notebook was run with Python 3.13.
- Python packages:

```bash
pip install torch torchvision "transformers>=4.56" torchinfo numpy scipy matplotlib pillow tqdm jupyter
```

DINOv3 support in Hugging Face Transformers starts with version 4.56.0.

## Data and pretrained weights

1. **MPIIFaceGaze.** Download it from DaRUS: <https://doi.org/10.18419/darus-3240>. Each participant folder (`p00` to `p14`) must contain `pXX.txt`, `Calibration/screenSize.mat` and the image folders. The dataset is licensed under CC BY-NC-SA 4.0, for non-commercial use only.
2. **DINOv3 ViT-S/16.** Download `facebook/dinov3-vits16-pretrain-lvd1689m` from Hugging Face. The model is gated, so first log in and accept the DINOv3 License on its model page. Then run:

```bash
hf download facebook/dinov3-vits16-pretrain-lvd1689m --local-dir pretrained-models/dinov3-vits16-pretrain-lvd1689m
```

Older versions of `huggingface_hub` use `huggingface-cli download` instead of `hf download`.

## Folder layout

The paths come from the Settings cell. Folders marked "created" are made by the notebook.

```
FinalProject521/                                      <- PROJECT
├── gaze_pipeline.ipynb
├── doi-10.18419-darus-3240/MPIIFaceGaze/Data/Data/   <- MPII_DIR: folders p00 ... p14
├── pretrained-models/
│   └── dinov3-vits16-pretrain-lvd1689m/              <- BACKBONE
├── processed-images/                                 <- CROP_DIR (created)
│   ├── train/  val/  test/                           face crops and their mirror images
│   ├── augmentations.png
│   └── augmentations_random.png
└── trained-models/                                   <- TRAINED_DIR (created): one folder per run
```

## How to run

1. In the **Settings** cell, set `PROJECT` to your project folder. It is currently `/home/esadek/Documents/FinalProject521/`. Change `MPII_DIR` or `BACKBONE` too if your folders are named differently.
2. Start Jupyter from the folder that contains the notebook. The face-crop cell copies `gaze_pipeline.ipynb` into the run folder by its file name.
3. Run all cells in order. Each run re-creates the face crops (about 2 minutes) and then trains (about 42 minutes on an RTX 3090).

## Settings

| Setting | Value | Meaning |
| --- | --- | --- |
| `TEST_PEOPLE` | `["p13"]` | People held out for the final test |
| `VAL_PEOPLE` | `["p14"]` | People held out to pick the training epoch |
| `IMAGE_SIZE` | 256 | Side of the face crop, in pixels |
| `AUGMENT_CHANCE` | 0.35 | Chance of applying each optional webcam-fault augmentation |
| `NUM_VARIABLES` | 3 | Face position (x, y) and size, given to the model with the crop |
| `STAGE_1_EPOCHS` | 2 | Epochs that train only the head, with DINOv3 frozen |
| `STAGE_2_EPOCHS` | 15 | Epochs that train the whole model |
| `BATCH_SIZE` | 32 | Crops per batch |
| `LR_HEAD` | 3e-4 | Peak learning rate of the head |
| `LR_BACKBONE` | 3e-5 | Peak learning rate of DINOv3 in stage 2 |
| `WEIGHT_DECAY` | 0.05 | AdamW weight decay |
| `EMA_DECAY` | 0.9995 | Highest decay of the moving average of the weights |
| `HEAD_DROPOUT` | 0.1 | Dropout in the decoder head |
| `NUM_WORKERS` | 8 | Data-loading processes |
| `SEED` | 0 | Random seed |

## What the notebook does

1. **Face crops.** Each frame is cropped to a square centered on its six facial landmarks. The square's side is twice the larger side of the landmarks' bounding box, and the square is moved inside the photo if it would cross an edge. Each crop is resized to 256 × 256. The model also gets three numbers for the face's position and size in the frame, standardized with training-set statistics. Gaze labels are fractions of the screen's width and height, from the top-left corner. Frames whose target is off the screen are dropped. Every crop is also saved as a mirror image, with the gaze x and face x flipped to match.
2. **Augmentation.** Every training crop gets a random resized crop and a color jitter. Each of 8 webcam faults is then applied with probability `AUGMENT_CHANCE`: color cast, side light, shadow, motion blur, sensor noise, low resolution, Gaussian blur and JPEG compression. Validation and test crops are not augmented. Two figures show each augmentation at its strongest and three random passes. The random number generators are restored afterward, so drawing the figures does not change training.
3. **Model.** DINOv3 ViT-S/16 turns the crop into 256 patch features with 384 numbers each. A 2-layer transformer decoder with 6 heads works with 4 query tokens: one learned gaze token and three tokens built from the face variables. The gaze token, joined with the face variables, goes through a small MLP that outputs (x, y). Outputs are clamped to 0 to 1 at inference. The model has 26.4 million parameters, 81.7% of them in DINOv3.
4. **Metrics.** Errors are converted to centimeters with each person's screen size. The notebook reports Euclidean error, per-axis MAE, RMSE and R², the share of predictions within 5% and 10% of the screen, and error and bias in each region of a 3 × 3 screen grid.
5. **Training.** Training runs in two stages, using AdamW with one-cycle learning-rate schedules, L1 loss and bfloat16 autocast. Stage 1 trains only the head, and stage 2 trains everything. After every step the notebook updates an exponential moving average (EMA) of the weights, and it scores the averaged weights on the validation person after every epoch. The averaged weights from the epoch with the lowest validation loss become the final model. That was epoch 7 in the run above.
6. **Results.** The notebook prints the metrics table and times inference on the GPU and on one CPU thread, with float32 and TF32 off. It then saves the model, figures and CSV files, and renames the run folder.

## Outputs

While it runs, each run writes to `trained-models/<date>_<time>_unfinished/`. The last cell renames that folder to `trained-models/<date>_<time>_test<mean test error>cm/`. The folder contains:

| File | Contents |
| --- | --- |
| `gaze_pipeline.ipynb` | A copy of the notebook file at the start of the run |
| `history.csv` | Training and validation metrics, learning rates and elapsed minutes for every epoch, saved after each epoch |
| `learning_rate.csv` | Head and DINOv3 learning rates at every step |
| `error_analysis.csv` | Error and x/y bias in each of the 9 screen regions, for validation and test |
| `model_dinov3_<run>.pt` | Model weights, plus the mean and standard deviation used to standardize the face variables |
| `training_report_dinov3_<run>.png` | Loss and accuracy per epoch, predicted against true gaze, and error histograms |
| `error_analysis_dinov3_<run>.png` | Mean test error in each screen region |
| `examples_dinov3_<run>.png` | 15 random test crops with the true (green) and predicted (red) gaze points |

## Using a saved model

First run the notebook's import and Settings cells, the augmentation cell (which defines `to_tensor`) and the model cell (which defines `GazeModel`). `BACKBONE` must point to the DINOv3 folder. Then:

```python
checkpoint = torch.load("trained-models/<run>/model_dinov3_<run>.pt", map_location="cpu")
model = GazeModel()
model.load_state_dict(checkpoint["model"])
model.eval()

# face: a 256 x 256 RGB crop made as in "1. Face crops"
# face_x, face_y: center of the six landmarks as fractions of the frame's width and height
# face_w: side of the crop as a fraction of the frame's width
variables = (torch.tensor([face_x, face_y, face_w]) - checkpoint["var_mean"].cpu()) / checkpoint["var_std"].cpu()
with torch.no_grad():
    x, y = model(to_tensor(face).unsqueeze(0), variables.unsqueeze(0).float())[0].tolist()
# x, y: fractions of the screen's width and height, from the top-left corner
```

A live tracker also needs a face landmark detector that finds the same six landmarks as MPIIFaceGaze.

## Notes and limitations

- **Windows:** the Settings cell sets the multiprocessing start method to `fork`, which Windows does not support. To run on Windows, remove that line and set `NUM_WORKERS = 0`.
- **Single held-out people:** each held-out set is one person, and p14 also picks the epoch, so its error is slightly optimistic.
- **Camera position:** mirroring assumes the camera is centered above the screen.
- **Speed figures:** they cover only the model, timed in PyTorch on batches of 32. A browser runtime, single frames and a face detector would add time.

## References

Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., & Wilson, A. G. (2018). Averaging weights leads to wider optima and better generalization. In *Proceedings of the 34th Conference on Uncertainty in Artificial Intelligence* (pp. 875–884). PMLR.

Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022). Fine-tuning can distort pretrained features and underperform out-of-distribution. In *International Conference on Learning Representations*.

Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., Khalidov, V., Szafraniec, M., Yi, S., Ramamonjisoa, M., Massa, F., Haziza, D., Wehrstedt, L., Wang, J., Darcet, T., Moutakanni, T., Sentana, L., Roberts, C., Vedaldi, A., . . . Bojanowski, P. (2025). *DINOv3* (arXiv:2508.10104). arXiv.

Zhang, X., Sugano, Y., Fritz, M., & Bulling, A. (2017). It's written all over your face: Full-face appearance-based gaze estimation. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops* (pp. 2299–2308). IEEE.
