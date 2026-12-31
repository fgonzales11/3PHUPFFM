# The site as a Hugging Face Space. `npm run space` in web/ of the source repository gathers
# the files next to this one.
FROM python:3.12-slim

WORKDIR /app
COPY web/service/requirements.txt web/service/
RUN pip install --no-cache-dir -r web/service/requirements.txt

COPY model model
COPY web web
ADD networks.tar.gz .
COPY site.tar .

RUN useradd --uid 1000 --create-home user
USER user

ENV PYTHONPATH=model:web PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
EXPOSE 7860
CMD ["python", "-m", "service.space", "site.tar", "7860"]
