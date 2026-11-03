import requests

API_URL = "http://localhost:8000"
# Umbral de similitud por defecto (Exp 8) si no se puede leer la referencia; el backend usa el del JSON.
FALLBACK_THRESHOLD = 0.668


def login(email, password):
    resp = requests.post(f"{API_URL}/auth/login", json={"email": email, "password": password})
    if resp.status_code == 200:
        return resp.json()["access_token"]
    return None


def register(email, password):
    resp = requests.post(f"{API_URL}/auth/register", json={"email": email, "password": password})
    return resp.json()


def verify(file1, file2, token, threshold: float = FALLBACK_THRESHOLD, tolerancia: float = 0.10):
    headers = {"Authorization": f"Bearer {token}"}
    files = {
        "file1": (file1.name, file1.getvalue(), "image/jpeg"),
        "file2": (file2.name, file2.getvalue(), "image/jpeg"),
    }
    params = {"threshold": threshold, "tolerancia": tolerancia}
    resp = requests.post(
        f"{API_URL}/verification/",
        files=files,
        headers=headers,
        params=params,
    )
    return resp.json()


def get_reference_scores(token):
    """Similitudes de referencia (validación cruzada del Exp 8). Lanza excepción si el backend falla."""
    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.get(f"{API_URL}/verification/reference-scores", headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()
