from django.db import transaction
from rest_framework import serializers
from rest_framework_simplejwt.serializers import TokenObtainPairSerializer

from inferences.models import InferenceRecord
from inferences.serializers import InferenceRecordSerializer

from .models import Animal, Farm, FarmUnit, Herd, HerdType


def _validate_coordinates_pair(latitude, longitude):
    if (latitude is None) != (longitude is None):
        raise serializers.ValidationError(
            "Informe latitude e longitude juntos, ou deixe ambos vazios."
        )


def _compute_herd_progress(herd: Herd) -> tuple[int, int, float]:
    total = getattr(herd, "animals_count_annotated", None)
    if total is None:
        total = herd.animals.count()
    inferred = getattr(herd, "inferred_animals_count_annotated", None)
    if inferred is None:
        inferred = herd.animals.filter(inferences__isnull=False).distinct().count()
    total_int = int(total)
    inferred_int = int(inferred)
    pct = round((inferred_int / total_int) * 100.0, 1) if total_int > 0 else 0.0
    return total_int, inferred_int, pct


def _resolve_animal_inferences(animal: Animal) -> tuple[list[InferenceRecord], InferenceRecord | None, InferenceRecord | None]:
    prefetched = getattr(animal, "prefetched_inferences", None)
    if prefetched is not None:
        records = list(prefetched)
    else:
        records = list(animal.inferences.select_related("measurement").order_by("-created_at"))
    latest = records[0] if records else None
    primary = next((rec for rec in records if rec.is_primary), None)
    return records, primary, latest


class FarmSerializer(serializers.ModelSerializer):
    """Perfil da conta autenticada (mantém contrato da Fase 1 + flags de papel/permissão)."""

    is_researcher = serializers.SerializerMethodField()

    class Meta:
        model = Farm
        fields = (
            "id",
            "name",
            "owner_name",
            "email",
            "species_focus",
            "is_superuser",
            "is_staff",
            "is_researcher",
            "created_at",
        )
        read_only_fields = ("id", "is_superuser", "is_staff", "is_researcher", "created_at")

    def get_is_researcher(self, obj: Farm) -> bool:
        return bool(obj.is_superuser or obj.is_researcher)


class FarmRegisterSerializer(serializers.ModelSerializer):
    password = serializers.CharField(write_only=True, min_length=6)
    latitude = serializers.FloatField(
        write_only=True, required=False, allow_null=True, min_value=-90.0, max_value=90.0
    )
    longitude = serializers.FloatField(
        write_only=True, required=False, allow_null=True, min_value=-180.0, max_value=180.0
    )

    class Meta:
        model = Farm
        fields = (
            "id",
            "name",
            "owner_name",
            "email",
            "password",
            "species_focus",
            "latitude",
            "longitude",
            "created_at",
        )
        read_only_fields = ("id", "created_at")

    def validate(self, attrs):
        _validate_coordinates_pair(attrs.get("latitude"), attrs.get("longitude"))
        return attrs

    def create(self, validated_data):
        password = validated_data.pop("password")
        latitude = validated_data.pop("latitude", None)
        longitude = validated_data.pop("longitude", None)

        with transaction.atomic():
            account = Farm.objects.create_user(password=password, **validated_data)
            FarmUnit.objects.create(
                owner=account,
                name=account.name,
                species_focus=account.species_focus,
                latitude=latitude,
                longitude=longitude,
            )
        return account


class FarmTokenObtainPairSerializer(TokenObtainPairSerializer):
    """Retorna os tokens JWT acompanhados dos dados e permissões da conta autenticada."""

    def validate(self, attrs):
        data = super().validate(attrs)
        data["farm"] = FarmSerializer(self.user).data
        return data


class HerdSummarySerializer(serializers.ModelSerializer):
    """Resumo de rebanho retornado dentro de cada fazenda com progresso de inferência."""

    herd_type_display = serializers.CharField(source="get_herd_type_display", read_only=True)
    animals_count = serializers.SerializerMethodField()
    total_animals = serializers.SerializerMethodField()
    inferred_animals_count = serializers.SerializerMethodField()
    inferred_percentage = serializers.SerializerMethodField()

    class Meta:
        model = Herd
        fields = (
            "id",
            "name",
            "herd_type",
            "herd_type_display",
            "species",
            "animals_count",
            "total_animals",
            "inferred_animals_count",
            "inferred_percentage",
        )

    def get_animals_count(self, obj: Herd) -> int:
        return _compute_herd_progress(obj)[0]

    def get_total_animals(self, obj: Herd) -> int:
        return _compute_herd_progress(obj)[0]

    def get_inferred_animals_count(self, obj: Herd) -> int:
        return _compute_herd_progress(obj)[1]

    def get_inferred_percentage(self, obj: Herd) -> float:
        return _compute_herd_progress(obj)[2]


class FarmUnitSerializer(serializers.ModelSerializer):
    """Serializer completo de Fazenda (FarmUnit) com coordenadas e resumo dos rebanhos."""

    latitude = serializers.FloatField(required=False, allow_null=True, min_value=-90.0, max_value=90.0)
    longitude = serializers.FloatField(required=False, allow_null=True, min_value=-180.0, max_value=180.0)
    herds = HerdSummarySerializer(many=True, read_only=True)
    herds_count = serializers.SerializerMethodField()
    animals_count = serializers.SerializerMethodField()

    class Meta:
        model = FarmUnit
        fields = (
            "id",
            "name",
            "species_focus",
            "latitude",
            "longitude",
            "notes",
            "herds_count",
            "animals_count",
            "herds",
            "created_at",
            "updated_at",
        )
        read_only_fields = ("id", "herds_count", "animals_count", "herds", "created_at", "updated_at")

    def validate(self, attrs):
        lat = attrs.get("latitude", self.instance.latitude if self.instance else None)
        lng = attrs.get("longitude", self.instance.longitude if self.instance else None)
        _validate_coordinates_pair(lat, lng)
        return attrs

    def get_herds_count(self, obj: FarmUnit) -> int:
        annotated = getattr(obj, "herds_count_annotated", None)
        if annotated is not None:
            return int(annotated)
        return obj.herds.count()

    def get_animals_count(self, obj: FarmUnit) -> int:
        annotated = getattr(obj, "animals_count_annotated", None)
        if annotated is not None:
            return int(annotated)
        return Animal.objects.filter(herd__farm=obj).count()


class HerdSerializer(serializers.ModelSerializer):
    """Serializer para criação, edição e listagem de rebanhos com progresso de inferências."""

    farm_id = serializers.PrimaryKeyRelatedField(
        source="farm",
        queryset=FarmUnit.objects.none(),
        required=False,
    )
    farm_name = serializers.CharField(source="farm.name", read_only=True)
    herd_type = serializers.ChoiceField(choices=HerdType.choices, default=HerdType.CAPRINOS)
    herd_type_display = serializers.CharField(source="get_herd_type_display", read_only=True)
    animals_count = serializers.SerializerMethodField()
    total_animals = serializers.SerializerMethodField()
    inferred_animals_count = serializers.SerializerMethodField()
    inferred_percentage = serializers.SerializerMethodField()

    class Meta:
        model = Herd
        fields = (
            "id",
            "farm_id",
            "farm_name",
            "name",
            "herd_type",
            "herd_type_display",
            "species",
            "notes",
            "animals_count",
            "total_animals",
            "inferred_animals_count",
            "inferred_percentage",
            "created_at",
        )
        read_only_fields = (
            "id",
            "farm_name",
            "herd_type_display",
            "animals_count",
            "total_animals",
            "inferred_animals_count",
            "inferred_percentage",
            "created_at",
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        request = self.context.get("request")
        if request is not None and request.user.is_authenticated:
            self.fields["farm_id"].queryset = FarmUnit.objects.filter(owner=request.user)

    def validate(self, attrs):
        if not self.instance and "farm" not in attrs and "fixed_farm" not in self.context:
            raise serializers.ValidationError({"farm_id": "Informe a fazenda deste rebanho."})
        return attrs

    def create(self, validated_data):
        if "fixed_farm" in self.context:
            validated_data["farm"] = self.context["fixed_farm"]
        return super().create(validated_data)

    def get_animals_count(self, obj: Herd) -> int:
        return _compute_herd_progress(obj)[0]

    def get_total_animals(self, obj: Herd) -> int:
        return _compute_herd_progress(obj)[0]

    def get_inferred_animals_count(self, obj: Herd) -> int:
        return _compute_herd_progress(obj)[1]

    def get_inferred_percentage(self, obj: Herd) -> float:
        return _compute_herd_progress(obj)[2]


class AnimalSerializer(serializers.ModelSerializer):
    """Serializer de animal com dado de referência (inferência principal ou mais recente)."""

    herd_id = serializers.PrimaryKeyRelatedField(
        source="herd",
        queryset=Herd.objects.none(),
        required=False,
    )
    herd_name = serializers.CharField(source="herd.name", read_only=True)
    farm_id = serializers.UUIDField(source="herd.farm_id", read_only=True)
    farm_name = serializers.CharField(source="herd.farm.name", read_only=True)
    inferences_count = serializers.SerializerMethodField()
    reference_source = serializers.SerializerMethodField()
    primary_inference_id = serializers.SerializerMethodField()
    latest_inference_id = serializers.SerializerMethodField()
    reference_inference = serializers.SerializerMethodField()

    class Meta:
        model = Animal
        fields = (
            "id",
            "herd_id",
            "herd_name",
            "farm_id",
            "farm_name",
            "code_tag",
            "name",
            "species",
            "sex",
            "birth_date",
            "notes",
            "inferences_count",
            "reference_source",
            "primary_inference_id",
            "latest_inference_id",
            "reference_inference",
            "created_at",
        )
        read_only_fields = (
            "id",
            "herd_name",
            "farm_id",
            "farm_name",
            "inferences_count",
            "reference_source",
            "primary_inference_id",
            "latest_inference_id",
            "reference_inference",
            "created_at",
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        request = self.context.get("request")
        if request is not None and request.user.is_authenticated:
            self.fields["herd_id"].queryset = Herd.objects.filter(farm__owner=request.user)

    def validate(self, attrs):
        if not self.instance and "herd" not in attrs and "fixed_herd" not in self.context:
            raise serializers.ValidationError({"herd_id": "Informe o rebanho deste animal."})
        return attrs

    def create(self, validated_data):
        if "fixed_herd" in self.context:
            validated_data["herd"] = self.context["fixed_herd"]
        return super().create(validated_data)

    def get_inferences_count(self, obj: Animal) -> int:
        records, _, _ = _resolve_animal_inferences(obj)
        return len(records)

    def get_reference_source(self, obj: Animal) -> str:
        _, primary, latest = _resolve_animal_inferences(obj)
        if primary is not None:
            return "primary"
        if latest is not None:
            return "latest"
        return "none"

    def get_primary_inference_id(self, obj: Animal) -> str | None:
        _, primary, _ = _resolve_animal_inferences(obj)
        return str(primary.id) if primary is not None else None

    def get_latest_inference_id(self, obj: Animal) -> str | None:
        _, _, latest = _resolve_animal_inferences(obj)
        return str(latest.id) if latest is not None else None

    def get_reference_inference(self, obj: Animal):
        _, primary, latest = _resolve_animal_inferences(obj)
        chosen = primary or latest
        if chosen is None:
            return None
        return InferenceRecordSerializer(chosen, context=self.context).data


class SetPrimaryInferenceSerializer(serializers.Serializer):
    """Valida o payload para selecionar qual inferência é a principal de um animal."""

    inference_id = serializers.UUIDField()
