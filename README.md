# AI Text Summarizer

A production-ready, high-performance web application that leverages a fine-tuned T5 (Text-to-Text Transfer Transformer) model to generate concise, readable summaries of dialogs, articles, and long-form text.

---

## 🚀 Project Overview

This repository features a lightweight, single-page application (SPA) backed by FastAPI. The project is fully optimized for local development, production containerization, and immediate deployment to Hugging Face Spaces (Docker Space).

---

## ✨ Features

- **T5 Transformer Summarization**: Uses a locally loaded, fine-tuned sequence-to-sequence model to generate high-quality text summaries.
- **Dynamic Frontend**: Modern, dark-themed responsive UI with real-time character counters, clipboard paste/copy integrations, and smooth transitions.
- **FastAPI Backend**: Lifespan model loading (loads weights only once at startup) and optimized PyTorch inference (using `torch.no_grad()`).
- **Production Error Boundaries**: Handles empty inputs, server-side exceptions, and missing model resources gracefully, displaying human-friendly notifications to the user.
- **Dockerized Ready**: Fully configured `Dockerfile` that executes under a secure, non-root user account and incorporates a space-efficient CPU PyTorch build (~1.5GB total image size).
- **Hugging Face Spaces Support**: Dynamically reads environment ports and executes out-of-the-box in Hugging Face Docker Spaces.

---

## 🛠️ Tech Stack

- **Backend**: FastAPI, Uvicorn, Pydantic, Jinja2 (HTML Templates)
- **Machine Learning**: PyTorch, Hugging Face Transformers
- **Frontend**: Vanilla HTML5, CSS3, and JavaScript (ES6)
- **Deployment**: Docker (Linux-slim based)

---

## 📁 Folder Structure

```text
/
├── app.py                  # Core FastAPI application and API routes
├── requirements.txt        # Python package dependencies
├── Dockerfile              # Containerization configuration (non-root UID 1000)
├── .dockerignore           # Excluded paths from Docker context
├── .gitignore              # Git excluded file patterns
├── LICENSE                 # MIT License details
├── README.md               # Project documentation
├── templates/              # HTML layout templates
│   └── index.html          # Web UI interface
└── saved_summary_model/    # Model checkpoint and configurations
    ├── config.json         # Model configuration parameters
    ├── generation_config.json
    ├── model.safetensors   # Fine-tuned model weights (~242MB)
    ├── tokenizer.json      # Fast tokenizer configuration
    └── tokenizer_config.json
```

---

## 📦 Installation & Local Setup

### Prerequisites

- Python 3.10 or higher
- Git (optional, for version control)

### 1. Clone the repository

```bash
git clone https://github.com/your-username/ai-text-summarizer.git
cd ai-text-summarizer
```

### 2. Create and Activate a Virtual Environment

On Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```

On macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Server

```bash
uvicorn app:app --reload
```

Open your browser and navigate to `http://127.0.0.1:8000` to use the application.

---

## 🐳 Docker Deployment

### 1. Build the Docker Image

The build uses a PyTorch CPU override to keep the container lightweight:
```bash
docker build -t ai-text-summarizer .
```

### 2. Run the Container

```bash
docker run -p 7860:7860 -e PORT=7860 ai-text-summarizer
```

The application will be accessible at `http://localhost:7860`.

---

## 🖥️ Screenshots

<!-- Placeholders for application screenshots -->
| Application Interface | Active Summarization State |
| :---: | :---: |
| ![UI Dashboard Placeholder](https://via.placeholder.com/600x350/0f0f0f/ffffff?text=AI+Text+Summarizer+UI) | ![Summarizing State Placeholder](https://via.placeholder.com/600x350/0f0f0f/ffffff?text=Summarization+In+Progress) |

---

## 📈 Future Improvements

- **Model Quantization**: Quantize T5 weights to INT8 to decrease memory footprint and increase inference speed.
- **API Authentication**: Integrate API key validation (`X-API-Key`) for public deployments to secure the backend endpoints.
- **History Log**: Implement a browser-local (IndexedDB) history log of previous text inputs and summaries.
- **Multilingual Support**: Fine-tune or pair the summarizer with a translation model to handle multiple input languages.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
