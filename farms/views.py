from django.db.models import Count, Prefetch, Q
from django.shortcuts import get_object_or_404
from rest_framework import generics, permissions, status
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.tokens import RefreshToken
from rest_framework_simplejwt.views import TokenObtainPairView, TokenRefreshView

from inferences.models import InferenceRecord
from inferences.serializers import InferenceRecordSerializer
from inferences.views import set_primary_inference_atomic

from .models import Animal, FarmUnit, Herd
from .serializers import (
    AnimalSerializer,
    FarmRegisterSerializer,
    FarmSerializer,
    FarmTokenObtainPairSerializer,
    FarmUnitSerializer,
    HerdSerializer,
    SetPrimaryInferenceSerializer,
)


def _herd_annotated_queryset():
    return Herd.objects.annotate(
        animals_count_annotated=Count("animals", distinct=True),
        inferred_animals_count_annotated=Count(
            "animals",
            filter=Q(animals__inferences__isnull=False),
            distinct=True,
        ),
    ).order_by("name")


def _farm_unit_queryset_for(user):
    herds_qs = _herd_annotated_queryset()
    return (
        FarmUnit.objects.filter(owner=user)
        .prefetch_related(Prefetch("herds", queryset=herds_qs))
        .annotate(
            herds_count_annotated=Count("herds", distinct=True),
            animals_count_annotated=Count("herds__animals", distinct=True),
        )
        .order_by("name")
    )


def _herd_queryset_for(user):
    return _herd_annotated_queryset().filter(farm__owner=user).select_related("farm")


def _animal_queryset_for(user):
    inferences_qs = InferenceRecord.objects.select_related("measurement").order_by("-created_at")
    return (
        Animal.objects.filter(herd__farm__owner=user)
        .select_related("herd", "herd__farm")
        .prefetch_related(Prefetch("inferences", queryset=inferences_qs, to_attr="prefetched_inferences"))
        .order_by("code_tag")
    )


class FarmRegisterView(APIView):
    """Cadastro simples de conta/fazenda para testes e onboarding."""

    permission_classes = [permissions.AllowAny]

    def post(self, request):
        serializer = FarmRegisterSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        farm = serializer.save()

        refresh = RefreshToken.for_user(farm)
        return Response(
            {
                "farm": FarmSerializer(farm).data,
                "access": str(refresh.access_token),
                "refresh": str(refresh),
            },
            status=status.HTTP_201_CREATED,
        )


class FarmTokenObtainPairView(TokenObtainPairView):
    permission_classes = [permissions.AllowAny]
    serializer_class = FarmTokenObtainPairSerializer


class FarmTokenRefreshView(TokenRefreshView):
    permission_classes = [permissions.AllowAny]


class FarmProfileView(APIView):
    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        return Response(FarmSerializer(request.user).data, status=status.HTTP_200_OK)


class FarmUnitListCreateView(APIView):
    """GET /api/v1/farms/ e POST /api/v1/farms/ para as fazendas do usuário autenticado."""

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        queryset = _farm_unit_queryset_for(request.user)
        serializer = FarmUnitSerializer(queryset, many=True, context={"request": request})
        return Response(
            {"count": len(serializer.data), "results": serializer.data},
            status=status.HTTP_200_OK,
        )

    def post(self, request):
        serializer = FarmUnitSerializer(data=request.data, context={"request": request})
        serializer.is_valid(raise_exception=True)
        farm_unit = serializer.save(owner=request.user)
        refreshed = _farm_unit_queryset_for(request.user).get(pk=farm_unit.pk)
        return Response(
            FarmUnitSerializer(refreshed, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


class FarmUnitDetailView(generics.RetrieveUpdateDestroyAPIView):
    """GET / PATCH / PUT / DELETE /api/v1/farms/<uuid:pk>/."""

    permission_classes = [permissions.IsAuthenticated]
    serializer_class = FarmUnitSerializer

    def get_queryset(self):
        return _farm_unit_queryset_for(self.request.user)


class FarmHerdsListCreateView(APIView):
    """GET / POST /api/v1/farms/<uuid:farm_id>/herds/."""

    permission_classes = [permissions.IsAuthenticated]

    def _get_farm(self, request, farm_id):
        return get_object_or_404(FarmUnit, pk=farm_id, owner=request.user)

    def get(self, request, farm_id):
        farm_unit = self._get_farm(request, farm_id)
        queryset = _herd_queryset_for(request.user).filter(farm=farm_unit)
        serializer = HerdSerializer(queryset, many=True, context={"request": request})
        return Response(
            {"count": len(serializer.data), "results": serializer.data},
            status=status.HTTP_200_OK,
        )

    def post(self, request, farm_id):
        farm_unit = self._get_farm(request, farm_id)
        serializer = HerdSerializer(
            data=request.data,
            context={"request": request, "fixed_farm": farm_unit},
        )
        serializer.is_valid(raise_exception=True)
        herd = serializer.save()
        refreshed = _herd_queryset_for(request.user).get(pk=herd.pk)
        return Response(
            HerdSerializer(refreshed, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


class HerdListCreateView(APIView):
    """GET / POST /api/v1/herds/ (suporta filtro ?farm=<uuid>)."""

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        queryset = _herd_queryset_for(request.user)
        farm_id = request.query_params.get("farm")
        if farm_id:
            queryset = queryset.filter(farm_id=farm_id)
        serializer = HerdSerializer(queryset, many=True, context={"request": request})
        return Response(
            {"count": len(serializer.data), "results": serializer.data},
            status=status.HTTP_200_OK,
        )

    def post(self, request):
        serializer = HerdSerializer(data=request.data, context={"request": request})
        serializer.is_valid(raise_exception=True)
        herd = serializer.save()
        refreshed = _herd_queryset_for(request.user).get(pk=herd.pk)
        return Response(
            HerdSerializer(refreshed, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


class HerdDetailView(generics.RetrieveUpdateDestroyAPIView):
    """GET / PATCH / PUT / DELETE /api/v1/herds/<uuid:pk>/."""

    permission_classes = [permissions.IsAuthenticated]
    serializer_class = HerdSerializer

    def get_queryset(self):
        return _herd_queryset_for(self.request.user)


class HerdAnimalsListCreateView(APIView):
    """GET / POST /api/v1/herds/<uuid:herd_id>/animals/."""

    permission_classes = [permissions.IsAuthenticated]

    def _get_herd(self, request, herd_id):
        return get_object_or_404(Herd, pk=herd_id, farm__owner=request.user)

    def get(self, request, herd_id):
        herd = self._get_herd(request, herd_id)
        queryset = _animal_queryset_for(request.user).filter(herd=herd)
        serializer = AnimalSerializer(queryset, many=True, context={"request": request})
        return Response(
            {"count": len(serializer.data), "results": serializer.data},
            status=status.HTTP_200_OK,
        )

    def post(self, request, herd_id):
        herd = self._get_herd(request, herd_id)
        serializer = AnimalSerializer(
            data=request.data,
            context={"request": request, "fixed_herd": herd},
        )
        serializer.is_valid(raise_exception=True)
        animal = serializer.save()
        refreshed = _animal_queryset_for(request.user).get(pk=animal.pk)
        return Response(
            AnimalSerializer(refreshed, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


class AnimalListCreateView(APIView):
    """GET / POST /api/v1/animals/ (suporta filtros ?herd=<uuid> e ?farm=<uuid>)."""

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request):
        queryset = _animal_queryset_for(request.user)
        herd_id = request.query_params.get("herd")
        farm_id = request.query_params.get("farm")
        if herd_id:
            queryset = queryset.filter(herd_id=herd_id)
        if farm_id:
            queryset = queryset.filter(herd__farm_id=farm_id)
        serializer = AnimalSerializer(queryset, many=True, context={"request": request})
        return Response(
            {"count": len(serializer.data), "results": serializer.data},
            status=status.HTTP_200_OK,
        )

    def post(self, request):
        serializer = AnimalSerializer(data=request.data, context={"request": request})
        serializer.is_valid(raise_exception=True)
        animal = serializer.save()
        refreshed = _animal_queryset_for(request.user).get(pk=animal.pk)
        return Response(
            AnimalSerializer(refreshed, context={"request": request}).data,
            status=status.HTTP_201_CREATED,
        )


class AnimalDetailView(generics.RetrieveUpdateDestroyAPIView):
    """GET / PATCH / PUT / DELETE /api/v1/animals/<uuid:pk>/."""

    permission_classes = [permissions.IsAuthenticated]
    serializer_class = AnimalSerializer

    def get_queryset(self):
        return _animal_queryset_for(self.request.user)


class AnimalInferencesListView(APIView):
    """GET /api/v1/animals/<uuid:animal_id>/inferences/: histórico completo do animal + resumo ativo."""

    permission_classes = [permissions.IsAuthenticated]

    def get(self, request, animal_id):
        animal = get_object_or_404(_animal_queryset_for(request.user), pk=animal_id)
        records = getattr(animal, "prefetched_inferences", [])
        inferences_data = InferenceRecordSerializer(records, many=True, context={"request": request}).data
        animal_data = AnimalSerializer(animal, context={"request": request}).data
        return Response(
            {
                "animal": animal_data,
                "count": len(inferences_data),
                "results": inferences_data,
            },
            status=status.HTTP_200_OK,
        )


class AnimalPrimaryInferenceView(APIView):
    """POST /api/v1/animals/<uuid:animal_id>/primary-inference/: seleciona a inferência mais confiável."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request, animal_id):
        animal = get_object_or_404(Animal, pk=animal_id, herd__farm__owner=request.user)
        serializer = SetPrimaryInferenceSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        inference = get_object_or_404(
            InferenceRecord.objects.select_related("measurement"),
            pk=serializer.validated_data["inference_id"],
            animal=animal,
            farm=request.user,
        )
        updated_inf = set_primary_inference_atomic(inference)
        refreshed_animal = _animal_queryset_for(request.user).get(pk=animal.pk)
        return Response(
            {
                "animal": AnimalSerializer(refreshed_animal, context={"request": request}).data,
                "primary_inference": InferenceRecordSerializer(
                    updated_inf, context={"request": request}
                ).data,
            },
            status=status.HTTP_200_OK,
        )
