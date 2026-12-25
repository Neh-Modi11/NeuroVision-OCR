NeuroVision-OCR

AI-Powered Handwritten Digit Recognition & Explainable Deep Learning Workbench

NeuroVision-OCR is an interactive handwritten digit recognition system developed using Python, PyTorch, FastAPI, OpenCV, and Deep Learning.

The application uses a Convolutional Neural Network (CNN) trained on the MNIST handwritten digit dataset to recognize numerical digits from user drawings and uploaded images.

Beyond basic digit classification, the system integrates Grad-CAM explainability, multi-digit sequence recognition, probability visualization, uncertainty measurement, and an active learning feedback collection mechanism.

The project provides an interactive environment for understanding how deep learning models recognize handwritten digits, visualize their predictions, and evaluate their behavior under different image conditions.



1. Project Overview

Traditional handwritten digit recognition systems primarily focus on identifying numerical characters from images.

NeuroVision-OCR extends this functionality by combining digit recognition with model explainability, prediction analytics, and image preprocessing.

Users can draw numerical digits directly on an interactive canvas or upload handwritten digit images. The application processes the input, prepares it for the neural network, and generates predictions with corresponding confidence scores.

The system also provides visual explanations through Grad-CAM heatmaps and allows users to experiment with image transformations such as noise, blur, rotation, and color inversion.

Main Objectives

* Develop a CNN-based handwritten digit recognition system.
* Implement image preprocessing compatible with the MNIST dataset.
* Support single-digit and multi-digit numerical recognition.
* Provide visual explanations using Grad-CAM.
* Display prediction probabilities through interactive charts.
* Measure prediction uncertainty using entropy.
* Collect user corrections for future model improvement.
* Evaluate model robustness under different image conditions.


2. Key Features

2.1 Single-Digit Recognition

* Draw handwritten digits using an interactive canvas.
* Upload handwritten digit images.
* Predict numerical classes from 0 to 9.
* Display prediction confidence and uncertainty.

2.2 Multi-Digit Sequence Recognition

* Recognize multiple handwritten digits in one image.
* Detect individual digit regions using OpenCV contour detection.
* Separate digit regions and process them independently.
* Arrange recognized digits from left to right.
* Display the resulting numerical sequence.

2.3 Grad-CAM Explainability

* Generate Grad-CAM saliency heatmaps.
* Visualize important image regions influencing the prediction.
* Understand which parts of a handwritten digit activate the CNN.
* Improve the interpretability of model predictions.

2.4 Probability Distribution Visualization

The application provides three interactive chart options:

* Bar Graph: Displays the probability distribution for all ten numerical classes.
* Pie / Doughnut Chart: Represents the relative probability of each predicted class.
* Histogram / Area Chart: Visualizes probability variations across numerical classes.

2.5 Live Drift & Stress Testing

Experiment with different image transformations:

* Gaussian noise.
* Image blurring.
* Image rotation.
* Color inversion.

These controls help evaluate how image variations affect model predictions.

2.6 Active Learning Feedback

* Compare predicted digits with the actual handwritten labels.
* Select the correct numerical label.
* Save incorrectly predicted samples.
* Store correction information in a CSV file.
* Maintain feedback data for future model retraining and improvement.

Note: The current feedback mechanism collects and stores correction samples. Automatic incorporation of these corrections into the training process is not yet implemented.

2.7 Prediction Analytics

The application displays:

* Predicted digit.
* Prediction confidence.
* Normalized prediction entropy.
* Preprocessed 28×28 model input.
* Grad-CAM visualization.
* Probability distribution for all ten classes.


3. Technology Stack

Technology	Purpose
Python	Core programming language
PyTorch	CNN development and model training
Torchvision	MNIST dataset and image transformations
FastAPI	Backend API development
Uvicorn	ASGI server
OpenCV	Image processing and digit segmentation
NumPy	Numerical computations
Pillow	Image handling and conversion
Pydantic	API request validation
HTML5	Frontend structure
CSS / Tailwind CSS	User interface and styling
JavaScript	Frontend functionality
Chart.js	Probability visualization

Development Environment

* Visual Studio Code
* Python
* Git
* GitHub
* Windows / macOS / Linux


4. System Architecture

NeuroVision-OCR follows a frontend-backend-machine learning architecture.

Architecture Components

1. Frontend Layer

The frontend is developed using HTML, Tailwind CSS, and JavaScript.

Responsibilities:

* Accept handwritten digit drawings.
* Upload image files.
* Provide image transformation controls.
* Send prediction requests to the backend.
* Display predictions and confidence scores.
* Visualize probability charts and Grad-CAM heatmaps.

2. Backend Layer

FastAPI manages communication between the frontend and the machine learning model.

Responsibilities:

* Receive image data through API requests.
* Decode uploaded images.
* Apply image transformations.
* Perform image preprocessing.
* Execute model inference.
* Return prediction results and visualizations.
* Store user correction information.

3. Machine Learning Layer

The machine learning component uses a PyTorch-based CNN.

Responsibilities:

* Extract image features.
* Learn handwritten digit patterns.
* Classify images into ten numerical categories.
* Generate probability distributions.
* Calculate Grad-CAM visualizations.

 4. System Architecture & Workflow

NeuroVision-OCR follows a modular architecture that connects the
user interface, API backend, image-processing pipeline, deep
learning model, explainability engine, and feedback mechanism.

 Overall System Workflow

```mermaid
flowchart TD
    A(["User"]) --> B["Draw Digit or Upload Image"]

    B --> C["Frontend Interface<br/>HTML, Tailwind CSS, JavaScript"]

    C --> D["Apply Input Settings<br/>Noise, Blur, Rotation, Inversion"]

    D --> E{"Select Recognition Mode"}

    E -->|Single Digit| F["POST /api/predict"]
    E -->|Multiple Digits| G["POST /api/predict_multi"]

    F --> H["FastAPI Backend"]
    G --> H

    H --> I["Image Decoding & Validation<br/>OpenCV"]

    I --> J["Image Preprocessing<br/>Grayscale, Thresholding,<br/>Resizing to 28 × 28,<br/>Normalization"]

    J --> K{"Recognition Pipeline"}

    K -->|Single Digit| L["PyTorch CNN Model"]
    K -->|Multiple Digits| M["Digit Segmentation<br/>& Individual Cropping"]

    M --> N["Preprocess Each Digit"]
    N --> L

    L --> O["Digit Classification"]
    O --> P["Softmax Probability Distribution"]

    P --> Q["Prediction & Confidence"]
    P --> R["Uncertainty Calculation<br/>Entropy"]

    O --> S["Grad-CAM Explainability"]
    S --> T["Generate Saliency Heatmap"]

    Q --> U["Backend JSON Response"]
    R --> U
    T --> U

    U --> V["Frontend Result Dashboard"]

    V --> W["Predicted Digit / Sequence"]
    V --> X["Probability Distribution Charts"]
    V --> Y["Confidence & Entropy"]
    V --> Z["Grad-CAM Visualization"]

    Z --> AA{"Is Prediction Correct?"}

    AA -->|Yes| AB(["Continue Recognition"])
    AA -->|No| AC["User Selects Correct Label"]

    AC --> AD["POST /api/feedback"]
    AD --> AE["Save Correction Sample"]
    AE --> AF["Feedback Dataset / Storage"]
    AF --> AG["Use Samples for Future Retraining"]

    AG --> AH(["Updated Model After Retraining"])
```
 Architecture Components

| Component | Technology | Responsibility |
|---|---|---|
| Frontend | HTML, CSS, JavaScript | Drawing, uploading and displaying results |
| Backend | FastAPI | API endpoints and request handling |
| Image Processing | OpenCV | Image decoding and preprocessing |
| Deep Learning | PyTorch CNN | Handwritten digit classification |
| Explainability | Grad-CAM | Visualizing important image regions |
| Visualization | Chart.js | Probability distribution charts |
| Active Learning | Python, FastAPI | Collecting user corrections |
| Model Training | PyTorch | Training and retraining the CNN |

 Recognition Process

1. The user draws a digit or uploads an image.
2. The frontend sends the image and selected processing settings to the backend.
3. The backend decodes and preprocesses the image.
4. The image is resized and normalized to the model's 28 × 28 input format.
5. The CNN extracts features and predicts the digit.
6. Softmax calculates the probability distribution across digits 0–9.
7. The system calculates prediction confidence and uncertainty.
8. Grad-CAM generates a heatmap explaining the model's prediction.
9. The backend returns the results to the frontend.
10. The dashboard displays the prediction, probability charts and explainability visualization.

 Active Learning Process

When a prediction is incorrect, the user can select the correct digit and submit feedback.

The system saves the correction sample for future model improvement. The collected samples can subsequently be used in a separate model retraining process.

**Note:** Saving feedback does not automatically retrain or update the currently loaded model.

5. CNN Model Architecture

The project uses a Convolutional Neural Network implemented using PyTorch.

The model is designed to classify handwritten images into ten numerical categories (0–9).

CNN Architecture

Layer	Configuration	Purpose
Input	1 × 28 × 28	Grayscale image
Convolution 1	1 → 32 filters, 3×3	Initial feature extraction
Batch Normalization 1	32 channels	Training stabilization
Max Pooling 1	2×2	Spatial reduction
Convolution 2	32 → 64 filters, 3×3	Deeper feature extraction
Batch Normalization 2	64 channels	Normalization
Max Pooling 2	2×2	Spatial reduction
Convolution 3	64 → 128 filters, 3×3	High-level feature extraction
Batch Normalization 3	128 channels	Normalization
Max Pooling 3	2×2	Final spatial reduction
Fully Connected 1	1152 → 256	Feature learning
Dropout	0.25	Regularization
Output Layer	256 → 10	Digit classification

Important Deep Learning Concepts

* Convolution: Extracts important patterns and visual features from images.
* ReLU: Introduces non-linearity into the neural network.
* Batch Normalization: Stabilizes the learning process.
* Max Pooling: Reduces spatial dimensions while retaining important features.
* Dropout: Helps reduce overfitting.
* Fully Connected Layers: Learn relationships between extracted features.
* Softmax: Converts model logits into class probabilities.


6. Dataset Information

The project uses the MNIST Handwritten Digit Dataset.

MNIST contains grayscale handwritten numerical images representing digits from 0 to 9.

Dataset	Number of Images
Training Set	60,000
Testing Set	10,000
Image Dimensions	28 × 28
Color Channels	1 (Grayscale)
Number of Classes	10

The dataset is downloaded automatically using Torchvision when the training script is executed.

Data Augmentation

The training pipeline applies random affine transformations to improve robustness:

* Rotation up to 15 degrees.
* Translation up to 10% of image dimensions.
* Scaling between 0.85 and 1.15.

The images are converted into tensors and normalized using the MNIST mean and standard deviation.


7. Image Preprocessing Pipeline

Image preprocessing is an important part of handwritten digit recognition.

The system performs the following operations:

1. Convert the input image into grayscale.
2. Apply optional image transformations.
3. Detect the digit’s bounding box.
4. Crop the handwritten digit.
5. Resize the digit while maintaining its aspect ratio.
6. Place the digit inside a 28×28 black canvas.
7. Align the digit using its center of mass.
8. Normalize the image using MNIST normalization parameters.
9. Convert the processed image into a PyTorch tensor.

The resulting tensor is passed to the trained CNN model for prediction.


8. Grad-CAM Explainability

Grad-CAM stands for Gradient-weighted Class Activation Mapping.

It is an explainable AI technique used to visualize the image regions that contribute to a neural network’s prediction.

In this project:

1. The CNN extracts feature maps from its final convolutional layer.
2. Gradients are calculated for the predicted class.
3. The gradients are used to calculate feature-map importance weights.
4. The weighted feature maps are combined.
5. ReLU is applied to retain positive contributions.
6. The resulting activation map is resized and converted into a heatmap.
7. The heatmap is overlaid on the preprocessed digit image.

This visualization helps users understand which image regions influenced the model’s classification.


9. Uncertainty Measurement

The project calculates normalized prediction entropy to estimate uncertainty.

The entropy equation is:

H(P) = -Σ p(i) log(p(i)) / log(10)

Where:

* p(i) represents the probability assigned to class i.
* Ten possible numerical classes are considered.
* Lower entropy generally indicates a more concentrated probability distribution.
* Higher entropy indicates a more distributed probability distribution.

Entropy complements the confidence score when analyzing model predictions.


 10. Project Directory Structure

```text
NeuroVision-OCR/
│
├── data/                 # Dataset storage
├── models/               # Trained CNN model checkpoints
├── screenshots/          # Application screenshots
├── static/
│   └── index.html        # Web application frontend
│
├── app.py                # FastAPI backend and API endpoints
├── model.py              # CNN architecture and Grad-CAM
├── train_model.py        # Model training pipeline
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── .gitignore            # Git ignored files
```

 File Descriptions

| File / Directory | Description |
|---|---|
| `app.py` | Handles backend operations, prediction APIs and feedback storage. |
| `model.py` | Defines the PyTorch CNN architecture and Grad-CAM functionality. |
| `train_model.py` | Handles dataset loading, model training and checkpoint saving. |
| `static/index.html` | Provides the interactive web interface. |
| `models/` | Stores trained model checkpoints. |
| `data/` | Stores dataset-related files. |
| `screenshots/` | Contains application screenshots and visualization examples. |
| `requirements.txt` | Lists the required Python packages. |
| `.gitignore` | Excludes unnecessary files from Git tracking. |
| `README.md` | Contains project documentation and setup instructions. |
⸻

11. Installation and Setup Guide

Follow these instructions to install and execute NeuroVision-OCR locally.

Prerequisites

Install the following software:

1. Python 3.10 or later (Python 3.11 is recommended).
2. Visual Studio Code.
3. Git.
4. A modern web browser.
5. An internet connection for installing dependencies and downloading MNIST.

Step 1: Clone the GitHub Repository

Open your terminal and execute:

git clone https://github.com/Neh-Modi11/NeuroVision-OCR.git

Navigate into the project directory:

cd NeuroVision-OCR

Step 2: Open the Project in VS Code

code .

Alternatively, open VS Code and select the cloned project folder.

Step 3: Create a Virtual Environment

python -m venv venv

A virtual environment keeps project dependencies separate from other Python projects.

Step 4: Activate the Virtual Environment

Windows PowerShell:

.\venv\Scripts\Activate.ps1

If PowerShell blocks activation, execute:

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

Then activate the environment again.

Windows Command Prompt:

venv\Scripts\activate.bat

macOS / Linux:

source venv/bin/activate

After successful activation, (venv) should appear in your terminal.

Step 5: Upgrade pip

python -m pip install --upgrade pip

Step 6: Install Required Dependencies

pip install -r requirements.txt

This installs the required packages, including:

* PyTorch
* Torchvision
* FastAPI
* Uvicorn
* OpenCV
* NumPy
* Pillow
* Pydantic


12. Model Training

Before starting the application, train the CNN model.

Execute:

python train_model.py

What Happens During Training?

1. Detects the available computing device (CPU or CUDA GPU).
2. Downloads the MNIST training and testing datasets if necessary.
3. Applies data augmentation to training images.
4. Loads the CNN architecture.
5. Initializes the loss function and optimizer.
6. Trains the network for six epochs.
7. Evaluates the model on the MNIST testing dataset after each epoch.
8. Displays training loss and testing accuracy.
9. Saves the trained model checkpoint.

Training Configuration

Parameter	Value
Dataset	MNIST
Epochs	6
Training Batch Size	128
Testing Batch Size	256
Optimizer	AdamW
Learning Rate	0.001
Weight Decay	0.0001
Loss Function	Cross Entropy Loss
Learning Rate Scheduler	StepLR
Scheduler Step Size	3
Scheduler Gamma	0.5

Model Output

After successful training, the checkpoint is saved at:

models/digit_cnn.pt

This checkpoint is loaded by the FastAPI backend when the application starts.

Important: Training is required when the model checkpoint is unavailable or when you want to generate a new trained model.


13. Running the Application

After completing installation and model training, start the FastAPI server.

Execute:

uvicorn app:app --reload

When the server starts successfully, open your browser and visit:

http://127.0.0.1:8000

The NeuroVision-OCR dashboard should now be available locally.

Application Execution Workflow

1. Launch the application.
2. Check the model status indicator.
3. Draw a digit or upload a handwritten image.
4. Select the required recognition mode.
5. Click Analyze Drawing.
6. View the predicted digit and confidence.
7. Examine the Grad-CAM heatmap.
8. Analyze the probability distribution.
9. Experiment with noise, blur, rotation, and inversion.
10. If the prediction is incorrect, submit the correct label using the feedback section.


14. API Documentation

The backend exposes the following API endpoints.

Endpoint	Method	Purpose
/	GET	Serves the application frontend
/api/status	GET	Checks model availability, device and feedback count
/api/predict	POST	Performs single-digit recognition
/api/predict_multi	POST	Performs multi-digit sequence recognition
/api/feedback	POST	Stores user correction samples

API Request Workflow

Single-Digit Prediction

The frontend sends an image in Base64 format along with optional image transformation parameters.

The backend returns:

* Predicted digit.
* Confidence score.
* Probability distribution.
* Prediction entropy.
* Preprocessed image preview.
* Grad-CAM overlay.
* Bounding-box information.

Multi-Digit Prediction

The backend detects separate digit regions, processes them individually, and returns the recognized sequence along with individual predictions and confidence scores.

Feedback Submission

The feedback endpoint stores the original submitted image and correction metadata in the local feedback directory.

Interactive API Testing

FastAPI provides an automatically generated API documentation interface.

Visit:

http://127.0.0.1:8000/docs

Use this interface to inspect and test available API endpoints.


15. Troubleshooting

Problem 1: Model Missing

Cause: The trained model checkpoint is unavailable.

Solution:

python train_model.py

Problem 2: Module Not Found

Cause: Required Python packages are missing or the virtual environment is not activated.

Solution:

pip install -r requirements.txt

Problem 3: Port Already in Use

Cause: Another application is using port 8000.

Solution:

uvicorn app:app --reload --port 8001

Then visit:

http://127.0.0.1:8001

Problem 4: Empty Canvas Error

Cause: No digit is detected in the drawing area.

Solution: Draw a clear, visible digit and try again.

Problem 5: Poor Multi-Digit Recognition

Cause: Digits may be touching, too small, or incorrectly segmented.

Solution:

* Draw digits with sufficient spacing.
* Use clear handwritten strokes.
* Avoid overlapping characters.
* Use appropriate image dimensions.


16. Limitations

The current implementation has the following limitations:

* The model is trained on MNIST and may not recognize every real-world handwriting style accurately.
* Multi-digit segmentation relies on external contour detection and may struggle with touching or overlapping digits.
* The current model recognizes numerical digits rather than general handwritten text.
* Active learning currently stores correction samples but does not automatically retrain the CNN.
* Grad-CAM provides a visual explanation of model activation, not a guarantee that the prediction is correct.
* Prediction confidence should not be interpreted as guaranteed real-world accuracy.


17. Future Enhancements

Potential future improvements include:

* Automatic retraining using collected correction samples.
* Improved segmentation for connected handwritten digits.
* Support for handwritten mathematical expressions.
* Model performance comparison with alternative CNN architectures.
* Advanced model evaluation and confusion matrix visualization.
* Real-time prediction analytics.
* Model export and optimized inference.
* Deployment through cloud platforms.
* Improved responsive interface and user experience.


18. Learning Outcomes

This project provides practical experience with:

* Python programming.
* Deep Learning and CNN architecture.
* PyTorch model development.
* MNIST dataset processing.
* Image preprocessing using OpenCV.
* Computer Vision.
* Model training and evaluation.
* Explainable Artificial Intelligence.
* Grad-CAM visualization.
* Prediction probability analysis.
* Entropy-based uncertainty measurement.
* FastAPI backend development.
* REST API integration.
* Frontend and backend communication.
* Git and GitHub version control.


19. Author

Developed by: Neh Modi

Computer Engineering Student

Interested in Artificial Intelligence, Machine Learning, Deep Learning, and Cloud Computing.

* GitHub: Neh-Modi11
* Project Repository: NeuroVision-OCR


20. License

No open-source license has currently been specified for this repository. All rights are reserved by the author unless a license is added.


NeuroVision-OCR — Making Handwritten Digit Recognition More Explainable, Interactive, and Intelligent.

## Application Screenshots

NeuroVision-OCR provides three visualization modes for analyzing handwritten digit predictions.

### 1. Recognition of Number 38

**Input: 38**

| Bar Graph | Pie / Donut Chart | Histogram / Area |
|:---:|:---:|:---:|
| ![38 Bar](screenshots/Screenshot%202026-12-25%20065121.png) | ![38 Pie](screenshots/Screenshot%202026-12-25%20065140.png) | ![38 Histogram](screenshots/Screenshot%202026-12-25%20065154.png) |

### 2. Recognition of Number 47

**Input: 47**

| Bar Graph | Pie / Donut Chart | Histogram / Area |
|:---:|:---:|:---:|
| ![47 Bar](screenshots/Screenshot%202026-12-25%20065213.png) | ![47 Pie](screenshots/Screenshot%202026-12-25%20065229.png) | ![47 Histogram](screenshots/Screenshot%202026-12-25%20065249.png) |

### 3. Recognition of Number 72

**Input: 72**

| Bar Graph | Pie / Donut Chart | Histogram / Area |
|:---:|:---:|:---:|
| ![72 Bar](screenshots/Screenshot%202026-12-25%20065305.png) | ![72 Pie](screenshots/Screenshot%202026-12-25%20065419.png) | ![72 Histogram](screenshots/Screenshot%202026-12-25%20065433.png) |

### Visualization Highlights

- **Bar Graph:** Displays prediction probabilities across digits 0–9.
- **Pie / Donut Chart:** Represents the proportional probability distribution.
- **Histogram / Area:** Visualizes probability variations across digit classes.

These visualizations help demonstrate the model's classification behaviour and provide different ways to interpret prediction results.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Machine Learning | PyTorch, CNN |
| Image Processing | OpenCV, NumPy |
| Explainability | Grad-CAM |
| Frontend | HTML, JavaScript, Tailwind CSS |
| Visualization | Chart.js |
| Dataset | MNIST |

## Key Features

- Handwritten digit recognition using a PyTorch CNN.
- Single-digit and multi-digit recognition modes.
- Interactive drawing canvas and image upload.
- Grad-CAM visualization for model explainability.
- Prediction confidence and entropy measurement.
- Probability distribution using bar, pie and histogram charts.
- Active learning feedback collection for future model improvement.
- Image transformation and stress testing using noise, blur and rotation.

## Future Improvements

- Improve recognition accuracy across diverse handwriting styles.
- Enhance multi-digit segmentation and recognition.
- Expand training datasets for better generalization.
- Implement automated model retraining using validated feedback.
- Optimize inference speed and overall application performance.
