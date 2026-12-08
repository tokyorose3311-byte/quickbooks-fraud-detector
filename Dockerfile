# 1. Start with an official, lightweight Python image
FROM python:3.11-slim

# 2. Create and move into an app folder inside the container
WORKDIR /app

# 3. Copy the dependency list first and install it (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the application code into the container
COPY . .

# 5. Train the model at build time, so the image is self-contained and
#    b2b_fraud_model.pkl never has to be committed to git
RUN python train.py

# 6. Open port 8000 so external web traffic can reach the FastAPI app
EXPOSE 8000

# 7. Start the FastAPI web server when the container launches
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
