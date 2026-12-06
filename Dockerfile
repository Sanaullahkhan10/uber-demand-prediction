# The base image: a small Python 3.12 (we use Python 3.12 on our own computer)
FROM python:3.12-slim

# The folder inside the container where everything lives
WORKDIR /app

# Install the libraries first. Docker remembers this step, so when only our code
# changes, the next build skips it and is much faster.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# The code the app imports (the shared MLflow settings)
COPY src/__init__.py ./src/__init__.py
COPY src/tracking.py ./src/tracking.py

# The data and the saved objects the app needs.
# (The model itself is NOT copied: the app loads the production model from the MLflow registry.)
COPY data/external/plot_data.csv ./data/external/plot_data.csv
COPY data/processed/test.csv ./data/processed/test.csv
COPY models/encoder.joblib models/scaler.joblib models/mb_kmeans.joblib ./models/

# The app itself
COPY app.py .

# Do not run the app as the all-powerful root user: use a normal user instead
RUN useradd --create-home appuser
USER appuser

# The app listens on port 8000 inside the container
EXPOSE 8000

# Start the app (listen on all addresses, so it can be reached from outside the container)
CMD ["streamlit", "run", "app.py", "--server.port", "8000", "--server.address", "0.0.0.0", "--server.headless", "true", "--browser.gatherUsageStats", "false"]