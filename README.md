# Oxford-IIIT Pet Segmentation

Binary segmentation of pets (pet vs. everything else) on the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), built with TensorFlow/Keras. The notebook compares a U-Net trained from scratch with a U-Net-style model that uses a frozen, ImageNet-pretrained MobileNetV2 encoder.

## Results (test set)

| Model | Loss (BCE) | IoU | Dice |
| :--- | :---: | :---: | :---: |
| Custom U-Net (from scratch) | 0.1600 | 81.04% | 87.64% |
| MobileNetV2 encoder + decoder | **0.1134** | **86.67%** | **91.43%** |

IoU is computed for the pet class at a 0.5 threshold. Dice is computed per image and then averaged.

![Sample predictions from the MobileNetV2 model](images/predictions.png)

### Training curves (MobileNetV2)

![Dice, IoU and loss curves](images/training_curves.png)

## Data

- Loaded with `tensorflow-datasets` (`oxford_iiit_pet:4.0.0`)
- Split: 90% of `train` for training, 10% for validation, `test` for evaluation
- Images resized to 224×224 and scaled to [0, 1]; masks resized with nearest-neighbour
- Target mask: trimap value `1` (pet). Background and border pixels are treated as negative
- Augmentation: random horizontal flip, brightness and contrast

## Models

**Custom U-Net:** three encoder levels (32, 64, 128 filters), a 256-filter bottleneck with dropout 0.3, and a matching decoder with skip connections.

**Transfer learning:** frozen MobileNetV2 encoder, with skip connections from five of its layers into an upsampling decoder.

## Training

| Setting | Value |
| :--- | :--- |
| Optimizer | Adam |
| Loss | Binary cross-entropy |
| Batch size | 32 |
| Max epochs | 50 (U-Net), 20 (MobileNetV2) |
| Callbacks | ReduceLROnPlateau, EarlyStopping (restores best weights) |
| Precision | Mixed `float16` |
| Seed | 42 |

## How to run

The notebook was written for Google Colab with a GPU runtime.

1. Open `OXFORD_PET_1.ipynb` in Colab.
2. Select a GPU runtime.
3. Run all cells. The dataset is downloaded automatically.

The saving step mounts Google Drive and writes the trained model to `MyDrive/pet_segmentation_models/transfer_model_mobilenetv2.keras`. To run locally, install `tensorflow`, `tensorflow-datasets`, `importlib_resources`, `matplotlib` and `numpy`, and replace the Drive cell with a local save path. Model weights are not included in this repository.
