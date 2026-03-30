# Text-to-Image Retrieval API

A high-performance Text-to-Image Retrieval System utilizing OpenAI's **CLIP** model and **ChromaDB**. This project allows users to search through a local dataset of images using natural language queries. It features a robust FastAPI backend and a stunning, responsive Web UI.

## Features

- **Semantic Search**: Uses CLIP embeddings to find images based on text descriptions (e.g., "a dog playing in the park").
- **Fast Similarity Search**: Powered by ChromaDB for persistent, rapid vector queries.
- **REST API**: A fully functional FastAPI backend with Pydantic validation and CORS support.
- **Modern Web UI**: A beautiful, glassmorphism-styled frontend built with vanilla HTML, CSS, and JavaScript.

## Prerequisites

- Python 3.8+
- Required libraries are listed in `requirements.txt`.

## Setup and Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure you also install `fastapi` and `uvicorn` if they are not included in your base requirements: `pip install fastapi uvicorn pydantic`)*

2. **Prepare your dataset:**
   Place your images in the `dataset/` directory.

3. **Embed the images (One-time Setup):**
   Run the embedding script to encode your dataset into ChromaDB.
   ```bash
   python embed_images.py
   ```

4. **Start the API Server:**
   ```bash
   python api.py
   # Alternatively: uvicorn api:app --reload --host 0.0.0.0 --port 8000
   ```

5. **Access the Web UI:**
   Open your browser and navigate to `http://127.0.0.1:8000`.

## Architecture Overview

- `image_retrieval.py`: The core engine integrating CLIP and ChromaDB.
- `embed_images.py`: A script to process and index the image dataset.
- `api.py`: FastAPI server handling `POST /search` and `GET /stats`.
- `index.html`: The frontend user interface.
- `config.py`: Centralized configuration settings.
