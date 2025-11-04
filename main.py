from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict

app = FastAPI(title="Recipoint Recommender API")


# ---------- MODELOS DE ENTRADA ----------

class User(BaseModel):
    id: int
    latitude: float
    longitude: float
    material_counts: Dict[str, float]  # Ej: {"plastic": 10.2, "paper": 5.4}


class Recipoint(BaseModel):
    id: int
    name: str
    latitude: float
    longitude: float
    rating: float
    accepted_materials: List[str]


class RecommendRequest(BaseModel):
    user: User
    recipoints: List[Recipoint]
    material_index: List[str]
    options: Dict[str, int] = {"n_recommendations": 5}


# ---------- UTILIDADES ----------

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the Haversine distance between two lat/lon coords in KM."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
         np.sin(dlon / 2) ** 2)
    return R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def build_vector(point: Recipoint, user: User, material_index):
    """Construye el vector para un punto limpio basado en:
    - Materiales aceptados (one-hot)
    - Preferencias del usuario (ponderación)
    - Distancia invertida
    - Rating normalizado"""
    # Materials one-hot
    materials_vec = np.array(
        [1 if m in point.accepted_materials else 0 for m in material_index]
    )

    # Weighted by user material frequency
    user_pref_vec = np.array(
        [user.material_counts.get(m, 0) for m in material_index]
    )
    if user_pref_vec.sum() > 0:
        user_pref_vec = user_pref_vec / user_pref_vec.sum()

    mat_score = materials_vec * user_pref_vec  # Element-wise multiplication

    # Distance score
    dist = haversine_distance(user.latitude, user.longitude,
                              point.latitude, point.longitude)
    dist_score = 1 / (1 + dist)  # score decays with distance

    # Rating normalized
    rating_score = (point.rating - 1) / 4  # In 0..1

    # Concatenate into single feature vector
    return np.concatenate([mat_score, [dist_score, rating_score]])


# ---------- ENDPOINT ----------

@app.post("/recommend")
def recommend(request: RecommendRequest):
    user = request.user
    points = request.recipoints
    k = request.options.get("n_recommendations", 5)
    material_index = request.material_index

    vectors = []
    for point in points:
        vec = build_vector(point, user, material_index)
        vectors.append(vec)

    vectors = np.array(vectors)  # Shape: num_points x num_features

    # Create reference user vector
    user_reference_vec = np.zeros_like(vectors[0])
    user_pref = np.array([user.material_counts.get(m, 0) for m in material_index])
    if user_pref.sum() > 0:
        user_pref = user_pref / user_pref.sum()
    user_reference_vec[:len(user_pref)] = user_pref
    user_reference_vec[-2] = 1.0  # Max distance score
    user_reference_vec[-1] = 1.0  # Max rating score

    similarities = cosine_similarity([user_reference_vec], vectors)[0]

    # Emparejar con IDs y ordenar
    recommendations = sorted(zip([p.id for p in points], similarities),
                             key=lambda x: x[1], reverse=True)

    return {
        "recommendations": [
            {"id": pid, "score": float(score)}
            for pid, score in recommendations[:k]
        ]
    }
