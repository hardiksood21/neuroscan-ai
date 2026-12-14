# Brain MRI classifier demo

A Streamlit research and education demo that classifies one uploaded brain MRI
slice into one of four model classes and displays a Grad-CAM visualization.

> **Not a medical device or diagnosis.** The model has not been validated in a
> hospital. Do not use its output to make medical decisions. A qualified
> radiologist must interpret real scans. Do not upload identifiable patient data.

## Run the app on Windows

From this folder, create and activate a virtual environment, then install the
dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the app:

```powershell
streamlit run app.py
```

The app loads `model.pt` when it starts. Keep that file beside `app.py`.

## Project files

- `app.py` - Streamlit interface, image upload, prediction, and Grad-CAM display.
- `common.py` - shared image preprocessing and model definitions.
- `model.pt` - trained model weights and confidence calibration values.
- `metrics.json` - test-set metrics shown in the app.
- `train.py` - training and evaluation script.
- `dataset/` - optional training data; it is not needed to run the app.

To train a model, install the same requirements and run:

```powershell
python train.py --data dataset
```

The dataset should contain `Training` and `Testing` folders, each with
`glioma`, `meningioma`, `notumor`, and `pituitary` subfolders of JPG or PNG
images. Training overwrites `model.pt` and `metrics.json`.
