FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy dataset and training script
COPY colon_cancer_dataset.csv .
COPY train.py .

CMD ["python", "train.py"]
