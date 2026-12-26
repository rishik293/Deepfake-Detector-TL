# Deepfake Detector

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanshi-717/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Install dependencies:

```bash
pip install -r requirements.txt
```



### 📖 Detailed Description

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

### 🎯 Pre-requisites & What You’ll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You’ll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.
### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)**
    - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
    - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
    - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
    - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
    - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
    - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
    - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
    - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
    - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
    - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
    - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

### 📦 Deliverables

- [ ]  End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ]  Deployed Streamlit / HuggingFace Spaces web app
- [ ]  GitHub repo with accuracy notes + 2-minute demo video

---

## Week 1 Implementation — CV Foundations & Face Extraction

### Overview
Built the end-to-end computer vision preprocessing pipeline (`week1/week1_pipeline.ipynb`):

`Input Video → Frame Extraction (1 FPS) → MediaPipe Face Detection → Bounding Box Visualization → Cropped Face Storage`

### Key Components
1. **Image & Tensor Foundations:** Loaded images with OpenCV, converted color spaces (`BGR` to `RGB`), resized images to `224×224`, performed center cropping, and converted NumPy arrays into normalized PyTorch tensors (`[3, 224, 224]`).
2. **Video Frame Extraction:** Used `cv2.VideoCapture` to read video FPS/frame counts and extract frames at a 1-second interval into `data/extracted_frames/`.
3. **Face Detection & Cropping:** Used MediaPipe's `FaceDetector` (`blaze_face_short_range`) to detect facial bounding boxes, clamp coordinates safely within image bounds, skip frames with zero detections, save annotated previews, and export cropped faces to `data/cropped_faces/`.

### Libraries Used
- **OpenCV (`cv2`):** Image I/O, BGR↔RGB conversion, resizing, video decoding, and bounding-box drawing.
- **MediaPipe (`mediapipe`):** Real-time face detection (`BlazeFace`).
- **PyTorch (`torch`):** Converting image arrays into normalized `(C, H, W)` tensors.
- **NumPy & Matplotlib:** Array slicing/cropping and visual verification.

### How to Run
1. Open `week1/week1_pipeline.ipynb` in Google Colab.
2. The sample image and video are already in week1/samples/. The first cell clones this repo, so no upload is needed.
3. Run all cells sequentially (`Runtime → Run all`) to generate extracted frames, annotated bounding-box previews, and cropped face images.

### Sample Outputs
Annotated frames (green box = detected face) and cropped faces:

![annotated](week1/outputs/annotated/annotated_frame_0000.jpg)
![face](week1/outputs/faces/frame_0000_face_0.jpg)

### Experiment: frame sampling
- 1 frame per second: 14 frames
- 1 frame every 10 frames: 33 frames

### Limitations
- BlazeFace short-range works best for faces within about 2 m. Small or distant faces may be missed.
- Frames with no detected face are skipped.

---

## Week 2: Pre-trained Deepfake Detection and Streamlit App

### What was asked and what I did
| Requirement | What I did |
|---|---|
| Understand pre-trained models, inference, logits, softmax | Loaded a Hugging Face model, printed its labels, logits and softmax probabilities (`week2/week2_inference.ipynb`) |
| Choose a deepfake model from Hugging Face | Compared 3 candidate models and chose one (see below) |
| Image → face detection → crop → classification → scores | `week2/pipeline.py` |
| Handle no face and multiple faces | No face shows a warning; every detected face gets its own prediction |
| Streamlit app | `week2/app.py` with upload, image display, detected faces, verdict and both scores |
| Invalid files | The app shows an error message instead of crashing |

### Model used
- **Face detector:** MediaPipe BlazeFace (short range), reused from Week 1.
- **Deepfake classifier:** [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection) from the Hugging Face Hub.
- **Architecture:** Vision Transformer (ViT-base), fine-tuned from `google/vit-base-patch16-224-in21k`.
- **Input:** RGB image resized and normalised to [224x224] by the model's own processor.
- **Output:** two labels, `Real` and `Fake`. Softmax turns the model's logits into a probability for each.
- **What it was trained to detect:** whether a face image is real or AI-generated, according to its model card. It was not built specifically for face-swap videos.
- **Mentor approval:** [approved on DATE / pending / mentors suggested X].

### Why I chose this model
- It solves the same two-class problem the assignment asks for (Real vs Fake).
- It is trained on face images, which matches our pipeline because we feed it face crops.
- It loads with Hugging Face `transformers` in a few lines, so I could focus on understanding inference.
- It is a Vision Transformer, which connects to what I learned in Week 1.
- It has an open license (Apache-2.0) and a model card that openly states its limitation: the author warns the training data is about 3 years old, so newer fakes may not be detected well.
- I did **not** choose it for its accuracy. The card reports about 99.3% accuracy on the author's own evaluation data, but I have not verified this, and it says little about the photos I test.
- [Optional, delete if you did not do this: I also compared it with `prithivMLmods/Deep-Fake-Detector-v2-Model` on the same test images, see the observations below.]

### Pipeline
Input image → MediaPipe face detection → face crop (20% margin) → preprocessing (resize and normalise) → ViT classifier → Real/Fake probabilities

1. The uploaded image is rotated correctly using its EXIF data and converted to RGB.
2. MediaPipe finds every face and returns a box for each.
3. Each face is cropped with a 20% margin so the forehead and chin are included.
4. The model's processor resizes and normalises each crop into a tensor of shape [1, 3, 224, 224].
5. The model outputs logits, and softmax converts them into probabilities for Real and Fake.
6. The app shows the verdict ("Real" or "AI-Manipulated") and both scores for each face.

### Files
- `week2/pipeline.py`: face detection, cropping and classification functions
- `week2/app.py`: Streamlit web app
- `week2/week2_inference.ipynb`: notebook where I explored the model step by step
- `week2/test_images/`, `week2/screenshots/`: test inputs and app screenshots

### Setup and how to run
**Locally**
```bash
pip install -r requirements.txt
streamlit run week2/app.py
```
**In Google Colab:** open `week2/week2_inference.ipynb`, run the cells in order, and open the tunnel link printed by the last cell. The first run downloads the model, which takes a minute.

### Screenshots
![Real face](week2/screenshots/real_face.png)
![Fake face](week2/screenshots/fake_face.png)
![No face detected](week2/screenshots/no_face.png)
![Invalid file](week2/screenshots/invalid_file.png)

### Test examples and observations
| Image | What it really is | Prediction | Real % / Fake % | Note |
|---|---|---|---|---|
| [file] | [real photo] | [Real] | [91 / 9] | [note] |
| [file] | [AI-generated face] | [Fake] | [..] | [note] |
| [file] | [no face] | [warning shown] | - | [note] |

Observations:
- [What the model got right and wrong, for example "it labelled X as Fake with Y% confidence".]
- [How scores changed with lighting, blur, compression or the crop margin.]
- [If you compared two models: where they agreed and disagreed.]

These are only [N] images, so they say nothing reliable about the model's overall accuracy.

### Limitations
- The model mostly detects AI-generated faces and may miss other kinds of manipulation such as face swaps.
- Its training data is a few years old, so newer generators may fool it.
- A high confidence score is not proof that the prediction is right.
- Face detection (BlazeFace short range) works best for faces within about 2 m, so small or distant faces may be missed.
- My test set is tiny, so I make no claim about accuracy.
