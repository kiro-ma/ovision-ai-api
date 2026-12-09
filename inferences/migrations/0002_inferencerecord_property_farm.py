import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("farms", "0002_phase2_farmunit_herd_animal"),
        ("inferences", "0001_initial"),
    ]

    operations = [
        migrations.AddField(
            model_name="inferencerecord",
            name="property_farm",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.SET_NULL,
                related_name="inferences",
                to="farms.farmunit",
            ),
        ),
    ]
