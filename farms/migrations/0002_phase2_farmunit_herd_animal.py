import uuid

import django.core.validators
import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models


def backfill_farm_units_and_herds(apps, schema_editor):
    Farm = apps.get_model("farms", "Farm")
    FarmUnit = apps.get_model("farms", "FarmUnit")
    Herd = apps.get_model("farms", "Herd")

    account_to_unit = {}
    for account in Farm.objects.all():
        unit = FarmUnit.objects.create(
            owner=account,
            name=account.name,
            species_focus=account.species_focus or "caprinos",
        )
        account_to_unit[account.id] = unit

    for herd in Herd.objects.all():
        unit = account_to_unit.get(herd.farm_id)
        if unit is not None:
            herd.farm_unit = unit
            herd.save(update_fields=["farm_unit"])


class Migration(migrations.Migration):

    dependencies = [
        ("farms", "0001_initial"),
    ]

    operations = [
        migrations.AlterModelOptions(
            name="farm",
            options={
                "ordering": ["-created_at"],
                "verbose_name": "Conta / Produtor",
                "verbose_name_plural": "Contas / Produtores",
            },
        ),
        migrations.AlterField(
            model_name="farm",
            name="name",
            field=models.CharField(max_length=150, verbose_name="Fazenda / Criação principal"),
        ),
        migrations.AddField(
            model_name="farm",
            name="is_researcher",
            field=models.BooleanField(default=False, verbose_name="Modo pesquisador / campo"),
        ),
        migrations.CreateModel(
            name="FarmUnit",
            fields=[
                ("id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ("name", models.CharField(max_length=150, verbose_name="Nome da fazenda")),
                ("species_focus", models.CharField(default="caprinos", max_length=100, verbose_name="Espécie foco")),
                (
                    "latitude",
                    models.FloatField(
                        blank=True,
                        null=True,
                        validators=[
                            django.core.validators.MinValueValidator(-90.0),
                            django.core.validators.MaxValueValidator(90.0),
                        ],
                        verbose_name="Latitude",
                    ),
                ),
                (
                    "longitude",
                    models.FloatField(
                        blank=True,
                        null=True,
                        validators=[
                            django.core.validators.MinValueValidator(-180.0),
                            django.core.validators.MaxValueValidator(180.0),
                        ],
                        verbose_name="Longitude",
                    ),
                ),
                ("notes", models.TextField(blank=True, default="", verbose_name="Observações")),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                (
                    "owner",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="managed_farms",
                        to=settings.AUTH_USER_MODEL,
                    ),
                ),
            ],
            options={
                "verbose_name": "Fazenda",
                "verbose_name_plural": "Fazendas",
                "ordering": ["name"],
            },
        ),
        migrations.AddField(
            model_name="herd",
            name="herd_type",
            field=models.CharField(
                choices=[
                    ("caprinos", "Caprinos"),
                    ("ovinos", "Ovinos"),
                    ("corte", "Corte"),
                    ("leite", "Leite"),
                    ("misto", "Misto"),
                    ("bovinos", "Bovinos"),
                ],
                default="caprinos",
                max_length=30,
                verbose_name="Tipo de rebanho",
            ),
        ),
        migrations.AlterField(
            model_name="herd",
            name="notes",
            field=models.TextField(blank=True, default="", verbose_name="Observações"),
        ),
        migrations.AddField(
            model_name="herd",
            name="farm_unit",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.CASCADE,
                related_name="herds_tmp",
                to="farms.farmunit",
            ),
        ),
        migrations.RunPython(backfill_farm_units_and_herds, migrations.RunPython.noop),
        migrations.RemoveField(
            model_name="herd",
            name="farm",
        ),
        migrations.RenameField(
            model_name="herd",
            old_name="farm_unit",
            new_name="farm",
        ),
        migrations.AlterField(
            model_name="herd",
            name="farm",
            field=models.ForeignKey(
                on_delete=django.db.models.deletion.CASCADE,
                related_name="herds",
                to="farms.farmunit",
            ),
        ),
        migrations.AddField(
            model_name="animal",
            name="name",
            field=models.CharField(blank=True, default="", max_length=120, verbose_name="Nome / apelido"),
        ),
        migrations.AddField(
            model_name="animal",
            name="notes",
            field=models.TextField(blank=True, default="", verbose_name="Observações"),
        ),
        migrations.AlterField(
            model_name="animal",
            name="sex",
            field=models.CharField(blank=True, default="", max_length=20, verbose_name="Sexo"),
        ),
    ]
