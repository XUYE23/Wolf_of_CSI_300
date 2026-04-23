FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml readme.md ./
COPY code ./code
COPY model ./model
COPY init.sh train.sh test.sh ./

RUN pip install --no-cache-dir pandas numpy pyarrow pyyaml scikit-learn
RUN chmod +x init.sh train.sh test.sh code/test/verify_reproduce.sh

CMD ["bash", "test.sh"]
