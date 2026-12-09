from django.urls import path

from .views import InferenceDetailView, InferenceListCreateView, InferenceSetPrimaryView

urlpatterns = [
    path("", InferenceListCreateView.as_view(), name="inference-list-create"),
    path("<uuid:pk>/", InferenceDetailView.as_view(), name="inference-detail"),
    path("<uuid:pk>/set-primary/", InferenceSetPrimaryView.as_view(), name="inference-set-primary"),
]
