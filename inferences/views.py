from django.db import transaction
from django.shortcuts import get_object_or_404
from rest_framework import permissions, status
from rest_framework.generics import RetrieveAPIView
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from inferences.models import InferenceRecord
from inferences.serializers import InferenceRecordSerializer, InferenceUploadSerializer
from inferences.services.inference_service import (
    InvalidImageError,
    NoAnimalDetectedError,
    run_inference_for_farm,
)


def set_primary_inference_atomic(inference: InferenceRecord) -> InferenceRecord:
    """Define atomicamente uma única inferência como principal para o animal vinculado."""
    if inference.animal_id is None:
        raise ValueError("Apenas inferências vinculadas a um animal podem ser marcadas como principais.")

    with transaction.atomic():
        InferenceRecord.objects.filter(
            animal_id=inference.animal_id,
            is_primary=True,
        ).exclude(pk=inference.pk).update(is_primary=False)
        if not inference.is_primary:
            inference.is_primary = True
            inference.save(update_fields=["is_primary"])
    return InferenceRecord.objects.select_related("measurement").get(pk=inference.pk)


class InferenceListCreateView(APIView):
    """
    GET /api/v1/inferences/: lista as inferências da conta autenticada (filtros opcionais: ?animal_id=&farm_id=).
    POST /api/v1/inferences/: recebe upload de imagem, executa YOLO Pose e retorna medidas + URL.
    """

    permission_classes = [permissions.IsAuthenticated]
    parser_classes = [MultiPartParser, FormParser]

    def get(self, request):
        queryset = InferenceRecord.objects.filter(farm=request.user).select_related("measurement")
        animal_id = request.query_params.get("animal_id")
        farm_id = request.query_params.get("farm_id")
        if animal_id:
            queryset = queryset.filter(animal_id=animal_id)
        if farm_id:
            queryset = queryset.filter(property_farm_id=farm_id)

        serializer = InferenceRecordSerializer(queryset, many=True, context={"request": request})
        return Response(
            {
                "count": len(serializer.data),
                "results": serializer.data,
            },
            status=status.HTTP_200_OK,
        )

    def post(self, request):
        upload_serializer = InferenceUploadSerializer(
            data=request.data,
            context={"request": request},
        )
        upload_serializer.is_valid(raise_exception=True)
        validated = upload_serializer.validated_data

        try:
            record = run_inference_for_farm(
                farm=request.user,
                uploaded_file=validated["uploaded_file"],
                distance_cm=validated.get("distance_cm"),
                conf_threshold=validated.get("conf_threshold", 0.25),
                imgsz=validated.get("imgsz", 1280),
                animal=validated.get("animal"),
                property_farm=validated.get("property_farm"),
            )
        except InvalidImageError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except NoAnimalDetectedError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_422_UNPROCESSABLE_ENTITY)

        output = InferenceRecordSerializer(record, context={"request": request})
        return Response(output.data, status=status.HTTP_201_CREATED)


class InferenceDetailView(RetrieveAPIView):
    """GET /api/v1/inferences/<uuid:pk>/: detalha uma inferência da conta autenticada."""

    permission_classes = [permissions.IsAuthenticated]
    serializer_class = InferenceRecordSerializer

    def get_queryset(self):
        return InferenceRecord.objects.filter(farm=self.request.user).select_related("measurement")


class InferenceSetPrimaryView(APIView):
    """POST /api/v1/inferences/<uuid:pk>/set-primary/: define esta inferência como a principal do animal."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request, pk):
        inference = get_object_or_404(
            InferenceRecord.objects.select_related("measurement", "animal", "animal__herd__farm"),
            pk=pk,
            farm=request.user,
        )
        if inference.animal_id is None:
            return Response(
                {"detail": "Esta inferência não está vinculada a nenhum animal."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        updated = set_primary_inference_atomic(inference)
        return Response(
            InferenceRecordSerializer(updated, context={"request": request}).data,
            status=status.HTTP_200_OK,
        )
