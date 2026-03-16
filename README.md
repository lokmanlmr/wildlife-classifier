# Wildlife Classifier

A deep learning project for classifying wildlife animal images into 6 species using transfer learning.

## Features
- MobileNetV2 transfer learning
- Data augmentation pipeline
- Fine-tuned model for species classification
- Prediction script included

## Classes
- Bear
- Bird
- Cat
- Leopard
- Otter
- Wolf

## Installation

### Prerequisites
- Python 3.9+
- pip or conda package manager

### Using pip
```bash
pip install -r requirements.txt
```

### Using conda
```bash
conda env create -f environment.yml
conda activate wildlife-classifier
```

## Quick Start
1. Organize images: `python sort_images.py`
2. Train model: `python train_model.py`
3. Make predictions: `python predict.py`

## Project Structure
- `train_model.py` - Training pipeline
- `predict.py` - Inference on single images
- `sort_images.py` - Data organization
- `PROJECT_DOCUMENTATION.md` - Full documentation
- `classes.csv` - Training labels
- `animals_sample.csv` - Test set files

## Model Details
- **Base Model**: MobileNetV2 (ImageNet pre-trained)
- **Fine-tuning**: Top 20 layers
- **Input Size**: 224×224
- **Classes**: 6
- **Validation Accuracy**: ~90-95%
