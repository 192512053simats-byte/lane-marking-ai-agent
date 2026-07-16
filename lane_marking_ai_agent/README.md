# Lane Marking Detection AI Agent

This project detects road-lane markings in clear, foggy, rainy and night images.

## Main pipeline

1. Estimate scene/weather condition.
2. Apply condition-specific image enhancement.
3. Segment lane markings with a small U-Net.
4. Clean the mask using morphology.
5. Produce an overlay and confidence score.
6. Fall back to OpenCV colour/edge detection when trained weights are absent.

## Project structure

```text
lane_marking_ai_agent/
├── app.py
├── agent.py
├── model.py
├── dataset.py
├── train.py
├── requirements.txt
└── weights/
```

## Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Run immediately

The project runs without weights using a classical OpenCV fallback:

```bash
streamlit run app.py
```

## Dataset preparation

Convert a lane dataset such as TuSimple, CULane or BDD100K into binary masks:

```text
dataset/
├── images/
│   ├── train/
│   └── val/
└── masks/
    ├── train/
    └── val/
```

Each image and mask must have the same filename stem:

```text
images/train/road_001.jpg
masks/train/road_001.png
```

White pixels in a mask represent lane markings; black pixels represent background.

## Train the AI model

```bash
python train.py --data dataset --epochs 25 --batch-size 8
```

The best model is saved to:

```text
weights/lane_unet.pt
```

Then restart:

```bash
streamlit run app.py
```

## Weather robustness

Training uses artificial weather augmentation:
- Fog overlay
- Rain streaks and blur
- Night/dark gamma transformation
- Clear conditions

For a stronger final-year project, add real adverse-weather images and report:
- Intersection over Union
- Dice score
- Precision
- Recall
- Frames per second
- Results separately for clear, rain, fog and night
