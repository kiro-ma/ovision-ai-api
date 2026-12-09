from django.contrib import admin
from django.contrib.auth.admin import UserAdmin

from .models import Animal, Farm, FarmUnit, Herd


@admin.register(Farm)
class FarmAdmin(UserAdmin):
    model = Farm
    list_display = (
        "email",
        "name",
        "owner_name",
        "species_focus",
        "is_superuser",
        "is_researcher",
        "is_staff",
        "created_at",
    )
    search_fields = ("email", "name", "owner_name")
    ordering = ("-created_at",)
    fieldsets = (
        (None, {"fields": ("email", "password")}),
        ("Dados da Conta", {"fields": ("name", "owner_name", "species_focus")}),
        (
            "Permissões",
            {
                "fields": (
                    "is_active",
                    "is_staff",
                    "is_superuser",
                    "is_researcher",
                    "groups",
                    "user_permissions",
                )
            },
        ),
    )
    add_fieldsets = (
        (
            None,
            {
                "classes": ("wide",),
                "fields": (
                    "email",
                    "name",
                    "owner_name",
                    "species_focus",
                    "is_superuser",
                    "is_researcher",
                    "password1",
                    "password2",
                ),
            },
        ),
    )


@admin.register(FarmUnit)
class FarmUnitAdmin(admin.ModelAdmin):
    list_display = ("name", "owner", "species_focus", "latitude", "longitude", "created_at")
    search_fields = ("name", "owner__email", "owner__name")


@admin.register(Herd)
class HerdAdmin(admin.ModelAdmin):
    list_display = ("name", "farm", "herd_type", "species", "created_at")
    list_filter = ("herd_type",)
    search_fields = ("name", "farm__name")


@admin.register(Animal)
class AnimalAdmin(admin.ModelAdmin):
    list_display = ("code_tag", "name", "herd", "species", "sex", "created_at")
    search_fields = ("code_tag", "name", "herd__name")
