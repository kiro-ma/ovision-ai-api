from io import StringIO

from django.core.management import call_command
from django.test import TestCase
from django.urls import reverse
from rest_framework import status
from rest_framework.test import APIClient

from farms.models import Animal, Farm, FarmUnit, Herd, HerdType


class FarmAuthTests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_register_login_refresh_and_profile_flags(self):
        register_payload = {
            "name": "Fazenda Capril Sul",
            "owner_name": "Maria Silva",
            "email": "maria@capril.local",
            "password": "segredo123",
            "species_focus": "caprinos",
            "latitude": -5.0892,
            "longitude": -42.8019,
        }
        res_reg = self.client.post(reverse("farm-register"), register_payload, format="json")
        self.assertEqual(res_reg.status_code, status.HTTP_201_CREATED)
        self.assertIn("access", res_reg.data)
        self.assertIn("refresh", res_reg.data)
        self.assertEqual(res_reg.data["farm"]["email"], "maria@capril.local")
        self.assertFalse(res_reg.data["farm"]["is_superuser"])
        self.assertFalse(res_reg.data["farm"]["is_researcher"])

        # O cadastro inicial já cria automaticamente a FarmUnit com coordenadas
        self.assertEqual(FarmUnit.objects.filter(owner__email="maria@capril.local").count(), 1)
        unit = FarmUnit.objects.get(owner__email="maria@capril.local")
        self.assertEqual(unit.latitude, -5.0892)
        self.assertEqual(unit.longitude, -42.8019)

        res_tok = self.client.post(
            reverse("token-obtain-pair"),
            {"email": "maria@capril.local", "password": "segredo123"},
            format="json",
        )
        self.assertEqual(res_tok.status_code, status.HTTP_200_OK)
        self.assertFalse(res_tok.data["farm"]["is_superuser"])
        access = res_tok.data["access"]
        refresh = res_tok.data["refresh"]

        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {access}")
        res_me = self.client.get(reverse("farm-profile"))
        self.assertEqual(res_me.status_code, status.HTTP_200_OK)
        self.assertEqual(res_me.data["name"], "Fazenda Capril Sul")
        self.assertFalse(res_me.data["is_superuser"])

        res_ref = self.client.post(reverse("token-refresh"), {"refresh": refresh}, format="json")
        self.assertEqual(res_ref.status_code, status.HTTP_200_OK)
        self.assertIn("access", res_ref.data)

    def test_superuser_flags_returned_on_login_and_me(self):
        Farm.objects.create_superuser(
            email="pesquisa@ovision.local",
            password="admin123",
            name="Pesquisa Ovision",
            owner_name="Equipe Campo",
        )
        res_tok = self.client.post(
            reverse("token-obtain-pair"),
            {"email": "pesquisa@ovision.local", "password": "admin123"},
            format="json",
        )
        self.assertEqual(res_tok.status_code, status.HTTP_200_OK)
        self.assertTrue(res_tok.data["farm"]["is_superuser"])
        self.assertTrue(res_tok.data["farm"]["is_researcher"])

        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {res_tok.data['access']}")
        res_me = self.client.get(reverse("farm-profile"))
        self.assertEqual(res_me.status_code, status.HTTP_200_OK)
        self.assertTrue(res_me.data["is_superuser"])
        self.assertTrue(res_me.data["is_researcher"])

    def test_seed_farm_command_is_idempotent(self):
        out1 = StringIO()
        call_command("seed_farm", stdout=out1)
        self.assertEqual(Farm.objects.filter(email="demo@ovision.local").count(), 1)
        self.assertGreaterEqual(FarmUnit.objects.filter(owner__email="demo@ovision.local").count(), 2)

        out2 = StringIO()
        call_command("seed_farm", stdout=out2)
        self.assertEqual(Farm.objects.filter(email="demo@ovision.local").count(), 1)
        farm = Farm.objects.get(email="demo@ovision.local")
        self.assertTrue(farm.check_password("ovision123"))
        self.assertFalse(farm.is_superuser)
        self.assertEqual(FarmUnit.objects.filter(owner=farm).count(), 2)


class Phase2FarmsHerdsAnimalsTests(TestCase):
    def setUp(self):
        self.user_a = Farm.objects.create_user(
            email="produtor_a@ovision.local",
            password="password123",
            name="Produtor A",
            owner_name="João",
        )
        self.user_b = Farm.objects.create_user(
            email="produtor_b@ovision.local",
            password="password123",
            name="Produtor B",
            owner_name="Ana",
        )
        self.client = APIClient()

    def _auth_as(self, user: Farm):
        res = self.client.post(
            reverse("token-obtain-pair"),
            {"email": user.email, "password": "password123"},
            format="json",
        )
        self.assertEqual(res.status_code, status.HTTP_200_OK)
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {res.data['access']}")

    def test_multiple_farms_geolocation_validation_herds_animals_and_summary(self):
        self._auth_as(self.user_a)

        # Validação de coordenadas parciais e fora de faixa
        bad_partial = self.client.post(
            reverse("farm-unit-list-create"),
            {"name": "Sem Long", "latitude": -5.0},
            format="json",
        )
        self.assertEqual(bad_partial.status_code, status.HTTP_400_BAD_REQUEST)

        bad_range = self.client.post(
            reverse("farm-unit-list-create"),
            {"name": "Invalida", "latitude": 120.0, "longitude": -42.0},
            format="json",
        )
        self.assertEqual(bad_range.status_code, status.HTTP_400_BAD_REQUEST)

        # Cria duas fazendas para o mesmo usuário
        res_f1 = self.client.post(
            reverse("farm-unit-list-create"),
            {
                "name": "Fazenda Norte",
                "species_focus": "caprinos",
                "latitude": -5.0892,
                "longitude": -42.8019,
            },
            format="json",
        )
        self.assertEqual(res_f1.status_code, status.HTTP_201_CREATED)
        f1_id = res_f1.data["id"]

        res_f2 = self.client.post(
            reverse("farm-unit-list-create"),
            {
                "name": "Fazenda Sul",
                "species_focus": "ovinos",
                "latitude": -5.1200,
                "longitude": -42.7900,
            },
            format="json",
        )
        self.assertEqual(res_f2.status_code, status.HTTP_201_CREATED)
        f2_id = res_f2.data["id"]

        # Cria rebanhos via rota aninhada /farms/<id>/herds/
        res_h1 = self.client.post(
            reverse("farm-herds-list-create", args=[f1_id]),
            {"name": "Matrizes", "herd_type": HerdType.CAPRINOS, "species": "caprino"},
            format="json",
        )
        self.assertEqual(res_h1.status_code, status.HTTP_201_CREATED)
        h1_id = res_h1.data["id"]

        res_h2 = self.client.post(
            reverse("farm-herds-list-create", args=[f1_id]),
            {"name": "Leiteiras", "herd_type": HerdType.LEITE, "species": "caprino"},
            format="json",
        )
        self.assertEqual(res_h2.status_code, status.HTTP_201_CREATED)
        h2_id = res_h2.data["id"]

        # Cria animais em h1 e h2 via /herds/<id>/animals/
        for tag in ("CAP-01", "CAP-02"):
            r = self.client.post(
                reverse("herd-animals-list-create", args=[h1_id]),
                {"code_tag": tag, "species": "caprino", "sex": "F"},
                format="json",
            )
            self.assertEqual(r.status_code, status.HTTP_201_CREATED)

        r_leite = self.client.post(
            reverse("herd-animals-list-create", args=[h2_id]),
            {"code_tag": "LEI-01", "species": "caprino", "sex": "F"},
            format="json",
        )
        self.assertEqual(r_leite.status_code, status.HTTP_201_CREATED)

        # Verifica resumo na listagem de fazendas (/api/v1/farms/)
        res_list = self.client.get(reverse("farm-unit-list-create"))
        self.assertEqual(res_list.status_code, status.HTTP_200_OK)
        self.assertEqual(res_list.data["count"], 2)

        f1_summary = next(item for item in res_list.data["results"] if item["id"] == f1_id)
        self.assertEqual(f1_summary["latitude"], -5.0892)
        self.assertEqual(f1_summary["longitude"], -42.8019)
        self.assertEqual(f1_summary["herds_count"], 2)
        self.assertEqual(f1_summary["animals_count"], 3)
        herds_by_name = {h["name"]: h for h in f1_summary["herds"]}
        self.assertEqual(herds_by_name["Matrizes"]["herd_type"], "caprinos")
        self.assertEqual(herds_by_name["Matrizes"]["herd_type_display"], "Caprinos")
        self.assertEqual(herds_by_name["Matrizes"]["animals_count"], 2)
        self.assertEqual(herds_by_name["Leiteiras"]["herd_type"], "leite")
        self.assertEqual(herds_by_name["Leiteiras"]["animals_count"], 1)

        # Verifica filtros de animais por farm e por herd
        res_by_farm = self.client.get(f"{reverse('animal-list-create')}?farm={f1_id}")
        self.assertEqual(res_by_farm.status_code, status.HTTP_200_OK)
        self.assertEqual(res_by_farm.data["count"], 3)

        res_by_herd = self.client.get(f"{reverse('animal-list-create')}?herd={h1_id}")
        self.assertEqual(res_by_herd.status_code, status.HTTP_200_OK)
        self.assertEqual(res_by_herd.data["count"], 2)

        # Isolamento: User B não acessa fazenda, rebanhos nem animais de User A
        self._auth_as(self.user_b)
        self.assertEqual(
            self.client.get(reverse("farm-unit-detail", args=[f1_id])).status_code,
            status.HTTP_404_NOT_FOUND,
        )
        self.assertEqual(
            self.client.get(reverse("farm-herds-list-create", args=[f2_id])).status_code,
            status.HTTP_404_NOT_FOUND,
        )
        self.assertEqual(
            self.client.post(
                reverse("herd-animals-list-create", args=[h1_id]),
                {"code_tag": "INV-01"},
                format="json",
            ).status_code,
            status.HTTP_404_NOT_FOUND,
        )
        self.assertEqual(Herd.objects.count(), 2)
        self.assertEqual(Animal.objects.count(), 3)
