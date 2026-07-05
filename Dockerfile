FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for OpenCV and NetworkX if needed
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose port (Render sets this dynamically, default to 8000)
EXPOSE 8000

# Start server using shell form to expand PORT variable
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
