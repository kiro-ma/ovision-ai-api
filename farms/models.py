import uuid

from django.conf import settings
from django.contrib.auth.models import AbstractBaseUser, PermissionsMixin
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models

from .managers import FarmManager


class HerdType(models.TextChoices):
    """Tipos padronizados de rebanho para a Fase 2."""

    CAPRINOS = "caprinos", "Caprinos"
    OVINOS = "ovinos", "Ovinos"
    CORTE = "corte", "Corte"
    LEITE = "leite", "Leite"
    MISTO = "misto", "Misto"
    BOVINOS = "bovinos", "Bovinos"


class Farm(AbstractBaseUser, PermissionsMixin):
    """
    Conta autenticável do produtor/usuário (AUTH_USER_MODEL mantido da Fase 1).
    Na Fase 2, uma conta autenticada pode possuir várias fazendas (FarmUnit).
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField("Fazenda / Criação principal", max_length=150)
    owner_name = models.CharField("Responsável", max_length=150)
    email = models.EmailField("E-mail", unique=True)
    species_focus = models.CharField("Espécie foco", max_length=100, default="caprinos")
    is_active = models.BooleanField(default=True)
    is_staff = models.BooleanField(default=False)
    is_researcher = models.BooleanField("Modo pesquisador / campo", default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    objects = FarmManager()

    USERNAME_FIELD = "email"
    REQUIRED_FIELDS = ["name", "owner_name"]

    class Meta:
        verbose_name = "Conta / Produtor"
        verbose_name_plural = "Contas / Produtores"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.name} ({self.email})"


class FarmUnit(models.Model):
    """
    Entidade Fazenda (Fase 2): um usuário autenticado pode possuir várias fazendas,
    cada uma com geolocalização (latitude/longitude) para exibição no mapa e seus rebanhos.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="managed_farms",
    )
    name = models.CharField("Nome da fazenda", max_length=150)
    species_focus = models.CharField("Espécie foco", max_length=100, default="caprinos")
    latitude = models.FloatField(
        "Latitude",
        null=True,
        blank=True,
        validators=[MinValueValidator(-90.0), MaxValueValidator(90.0)],
    )
    longitude = models.FloatField(
        "Longitude",
        null=True,
        blank=True,
        validators=[MinValueValidator(-180.0), MaxValueValidator(180.0)],
    )
    notes = models.TextField("Observações", blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Fazenda"
        verbose_name_plural = "Fazendas"
        ordering = ["name"]

    def __str__(self) -> str:
        return f"{self.name} ({self.owner.email})"


class Herd(models.Model):
    """Entidade HERD (Fase 2): agrupamento de animais por lote/rebanho dentro de uma fazenda."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    farm = models.ForeignKey(FarmUnit, on_delete=models.CASCADE, related_name="herds")
    name = models.CharField("Nome do rebanho", max_length=120)
    herd_type = models.CharField(
        "Tipo de rebanho",
        max_length=30,
        choices=HerdType.choices,
        default=HerdType.CAPRINOS,
    )
    species = models.CharField("Espécie", max_length=80, default="caprino")
    notes = models.TextField("Observações", blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "Rebanho"
        verbose_name_plural = "Rebanhos"
        ordering = ["name"]

    def __str__(self) -> str:
        return f"{self.name} ({self.get_herd_type_display()}) - {self.farm.name}"


class Animal(models.Model):
    """Entidade ANIMAL (Fase 2): identificação individual vinculada a um rebanho."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    herd = models.ForeignKey(
        Herd,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="animals",
    )
    code_tag = models.CharField("Brinco / identificação", max_length=80)
    name = models.CharField("Nome / apelido", max_length=120, blank=True, default="")
    species = models.CharField("Espécie", max_length=80, default="caprino")
    sex = models.CharField("Sexo", max_length=20, blank=True, default="")
    birth_date = models.DateField("Data de nascimento", null=True, blank=True)
    notes = models.TextField("Observações", blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "Animal"
        verbose_name_plural = "Animais"
        ordering = ["code_tag"]

    def __str__(self) -> str:
        return f"{self.code_tag} ({self.species})"
