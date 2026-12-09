from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("inferences", "0002_inferencerecord_property_farm"),
    ]

    operations = [
        migrations.AddField(
            model_name="inferencerecord",
            name="is_primary",
            field=models.BooleanField(
                db_index=True,
                default=False,
                verbose_name="Inferência principal (mais confiável)",
            ),
        ),
        migrations.AddConstraint(
            model_name="inferencerecord",
            constraint=models.UniqueConstraint(
                condition=models.Q(("animal__isnull", False), ("is_primary", True)),
                fields=("animal",),
                name="unique_primary_inference_per_animal",
            ),
        ),
    ]
