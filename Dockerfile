FROM python:3.12-slim

WORKDIR /app

# TODO (Exercice 12) : compléter ce Dockerfile
#   - copier requirements-api.txt et installer les dépendances AVANT de copier le code (cache des couches)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
#   - copier les dossiers src, api et models
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
#   - créer un utilisateur non root et exécuter l'application avec cet utilisateur
RUN useradd --create-home appuser
USER appuser
#   - exposer le port 8000 et lancer : uvicorn api.main:app --host 0.0.0.0 --port 8000
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
