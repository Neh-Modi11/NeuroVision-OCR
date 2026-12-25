# NeuroDigit Studio Pro (v2.5)

An advanced, portfolio-ready **Handwritten Digit Recognition & ML Debugging Workbench** built with **PyTorch**, **FastAPI**, **OpenCV**, **Tailwind CSS**, and **Chart.js**.

## Key Features
- **Single-Digit & Multi-Digit Sequence Recognition**: Connected-component contour segmentation for multi-digit numbers.
- **Grad-CAM Saliency Heatmap**: Visualizes exactly which strokes the CNN focused on.
- **28×28 Preprocessing Parity Preview**: Shows the centered, center-of-mass-aligned tensor the model actually sees.
- **Multi-Chart Probability Visualizer**: Switch between **Bar Graph**, **Pie / Donut Chart**, and **Histogram / Area Chart**.
- **Live Drift & Stress Tester**: Test model robustness against **noise**, **blur**, **rotation**, and **color inversion**.
- **Active Learning Feedback Loop**: Flag misclassified digits and save them to `data/feedback/corrections.csv` for future retraining.
- **Image Upload Support**: Upload photos of handwritten digits directly onto the canvas.

## How to Run in VS Code
1. Extract this ZIP file and open the `handwritten_digit_studio_pro` folder in **VS Code**.
2. Open the VS Code Terminal (`Ctrl + ~`) and create a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```
3. Install all required libraries:
   ```bash
   pip install -r requirements.txt
   ```
4. Train the MNIST CNN model (one-time step, saves `models/digit_cnn.pt`):
   ```bash
   python train_model.py
   ```
5. Start the FastAPI server:
   ```bash
   uvicorn app:app --reload
   ```
6. Open your browser at:
   `http://127.0.0.1:8000`
