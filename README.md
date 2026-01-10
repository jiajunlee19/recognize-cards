## Introduction
This repo documents the method used to train a model that recognize cards using YOLO11.

## Getting Started
Environment used: `python-3.10.9` with `CUDA 13.0`
1. Run `python.exe -m pip install --upgrade pip`
2. Run `pip install -r requirements.txt`

## Prepare Datasets
Datasets can be found in [https://roboflow.com/](https://roboflow.com/])
Datasets used is documented in [datasets/README.roboflow.txt](/datasets/README.roboflow.txt)

## Train, Validate and Predict
Main functions are defined in [main.py](/main.py).
1. To train, use `recognizeCards.train(data="datasets/data.yaml")`
2. To validate, use `recognizeCards.validate(trainedModel="runs/detect/train/weights/best.pt")`
3. To predict, use `recognizeCards.predict(trainedModel="runs/detect/train/weights/best.pt", images=["1.jpg"])`
4. To export, use `recognizeCards.export(trainedModel="runs/detect/train/weights/best.pt")`