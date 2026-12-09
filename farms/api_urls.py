from django.urls import path

from .views import (
    AnimalDetailView,
    AnimalInferencesListView,
    AnimalListCreateView,
    AnimalPrimaryInferenceView,
    FarmHerdsListCreateView,
    FarmUnitDetailView,
    FarmUnitListCreateView,
    HerdAnimalsListCreateView,
    HerdDetailView,
    HerdListCreateView,
)

urlpatterns = [
    path("farms/", FarmUnitListCreateView.as_view(), name="farm-unit-list-create"),
    path("farms/<uuid:pk>/", FarmUnitDetailView.as_view(), name="farm-unit-detail"),
    path("farms/<uuid:farm_id>/herds/", FarmHerdsListCreateView.as_view(), name="farm-herds-list-create"),
    path("herds/", HerdListCreateView.as_view(), name="herd-list-create"),
    path("herds/<uuid:pk>/", HerdDetailView.as_view(), name="herd-detail"),
    path("herds/<uuid:herd_id>/animals/", HerdAnimalsListCreateView.as_view(), name="herd-animals-list-create"),
    path("animals/", AnimalListCreateView.as_view(), name="animal-list-create"),
    path("animals/<uuid:pk>/", AnimalDetailView.as_view(), name="animal-detail"),
    path("animals/<uuid:animal_id>/inferences/", AnimalInferencesListView.as_view(), name="animal-inferences-list"),
    path(
        "animals/<uuid:animal_id>/primary-inference/",
        AnimalPrimaryInferenceView.as_view(),
        name="animal-primary-inference",
    ),
]
