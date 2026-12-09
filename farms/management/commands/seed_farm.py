from django.core.management.base import BaseCommand

from farms.models import Animal, Farm, FarmUnit, Herd, HerdType


class Command(BaseCommand):
    help = (
        "Cria ou atualiza uma conta de produtor padrão com fazendas geolocalizadas, "
        "rebanhos e animais para testes locais da API Ovision."
    )

    def add_arguments(self, parser):
        parser.add_argument("--email", default="demo@ovision.local", help="E-mail de login")
        parser.add_argument("--password", default="ovision123", help="Senha de acesso")
        parser.add_argument("--name", default="Fazenda Ovision Demo", help="Nome da fazenda principal")
        parser.add_argument("--owner-name", default="Produtor Demo", help="Nome do responsável")
        parser.add_argument("--species-focus", default="caprinos", help="Espécie principal")
        parser.add_argument(
            "--superuser",
            action="store_true",
            help="Marca a conta como superuser/pesquisador (acesso ao modo campo/pesquisa).",
        )
        parser.add_argument(
            "--no-sample-data",
            action="store_true",
            help="Não cria fazendas/rebanhos/animais de demonstração além da conta.",
        )

    def handle(self, *args, **options):
        email = options["email"].strip().lower()
        password = options["password"]
        is_super = bool(options["superuser"])

        account, created = Farm.objects.get_or_create(
            email=email,
            defaults={
                "name": options["name"],
                "owner_name": options["owner_name"],
                "species_focus": options["species_focus"],
                "is_superuser": is_super,
                "is_staff": is_super,
                "is_researcher": is_super,
            },
        )
        account.name = options["name"]
        account.owner_name = options["owner_name"]
        account.species_focus = options["species_focus"]
        if is_super:
            account.is_superuser = True
            account.is_staff = True
            account.is_researcher = True
        account.set_password(password)
        account.save()

        if not options["no_sample_data"]:
            farm_a, _ = FarmUnit.objects.get_or_create(
                owner=account,
                name=options["name"],
                defaults={
                    "species_focus": options["species_focus"],
                    "latitude": -5.0892,
                    "longitude": -42.8019,
                    "notes": "Fazenda principal de demonstração (Teresina - PI).",
                },
            )
            if farm_a.latitude is None and farm_a.longitude is None:
                farm_a.latitude = -5.0892
                farm_a.longitude = -42.8019
                farm_a.save(update_fields=["latitude", "longitude"])

            farm_b, _ = FarmUnit.objects.get_or_create(
                owner=account,
                name="Fazenda Riacho Fundo",
                defaults={
                    "species_focus": "caprinos e ovinos",
                    "latitude": -5.1185,
                    "longitude": -42.7820,
                    "notes": "Unidade secundária de recria e engorda.",
                },
            )

            herd_matrizes, _ = Herd.objects.get_or_create(
                farm=farm_a,
                name="Matrizes Caprinas",
                defaults={
                    "herd_type": HerdType.CAPRINOS,
                    "species": "caprino",
                    "notes": "Lote de matrizes reprodutoras.",
                },
            )
            herd_leite, _ = Herd.objects.get_or_create(
                farm=farm_a,
                name="Lote Leiteiro",
                defaults={
                    "herd_type": HerdType.LEITE,
                    "species": "caprino",
                    "notes": "Ordenha diária.",
                },
            )
            herd_corte, _ = Herd.objects.get_or_create(
                farm=farm_b,
                name="Engorda Corte",
                defaults={
                    "herd_type": HerdType.CORTE,
                    "species": "caprino",
                    "notes": "Lote em terminação.",
                },
            )
            herd_ovinos, _ = Herd.objects.get_or_create(
                farm=farm_b,
                name="Ovinos Santa Inês",
                defaults={
                    "herd_type": HerdType.OVINOS,
                    "species": "ovino",
                    "notes": "Rebanho ovino selecionado.",
                },
            )

            sample_animals = [
                (herd_matrizes, "CAP-001", "Estrela", "caprino", "F"),
                (herd_matrizes, "CAP-002", "Lua", "caprino", "F"),
                (herd_matrizes, "CAP-003", "Trovão", "caprino", "M"),
                (herd_leite, "LEI-010", "Branca", "caprino", "F"),
                (herd_leite, "LEI-011", "Canela", "caprino", "F"),
                (herd_corte, "COR-101", "Bode 101", "caprino", "M"),
                (herd_corte, "COR-102", "Bode 102", "caprino", "M"),
                (herd_ovinos, "OVI-201", "Sertão", "ovino", "M"),
            ]
            for herd, tag, animal_name, species, sex in sample_animals:
                Animal.objects.get_or_create(
                    herd=herd,
                    code_tag=tag,
                    defaults={"name": animal_name, "species": species, "sex": sex},
                )

        acao = "criada" if created else "atualizada"
        perfil = "SUPERUSER/PESQUISADOR" if account.is_superuser else "PRODUTOR"
        self.stdout.write(
            self.style.SUCCESS(
                f"Conta {acao} [{perfil}]: id={account.id} | email={account.email} | senha={password}"
            )
        )
