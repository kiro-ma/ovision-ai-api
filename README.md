# Ovision AI API — Visão Computacional & Gestão de Fazendas/Rebanhos

API REST desenvolvida com **Django**, **Django REST Framework** e **JWT (`djangorestframework-simplejwt`)** para:
* **Fase 1 (Pesquisa / Campo):** estimativa autônoma de pose (17 keypoints AP-10K com **YOLO Pose**) e biometria corporal de caprinos, com armazenamento de imagens anotadas em `MEDIA_ROOT`/`MEDIA_URL` e scripts CLI (`main.py`, `evaluate.py`, `estimate_distance.py`, `trainAP10k.py`).
* **Fase 2 (Produtor / Dono de Fazenda):** múltiplas fazendas (`FarmUnit`) por conta autenticada com geolocalização (`latitude`/`longitude`), gestão de rebanhos (`Herd` com `herd_type` padronizado), gestão de animais (`Animal`), resumo consolidado para o mapa do app Flutter, associação opcional de inferências a animais e controle de papel (`is_superuser` / `is_researcher`).

---

## Instalação, Migrações e Seed Local

```powershell
cd C:\Users\PC-KIRO\Documents\Projetos\ovision-ai-api
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python manage.py migrate
```

### Contas de teste (`seed_farm`)
* **Produtor comum (dono de fazenda — `is_superuser=False`):** cria 2 fazendas geolocalizadas, rebanhos e animais de exemplo:
  ```powershell
  python manage.py seed_farm
  ```
  Credenciais: `demo@ovision.local` / `ovision123`.

* **Superuser / Pesquisador (`is_superuser=True`, acesso ao modo campo/pesquisa na tela de login do app):**
  ```powershell
  python manage.py seed_farm --email admin@ovision.local --password admin123 --name "Pesquisa Ovision" --owner-name "Equipe Campo" --superuser
  ```

### Subir o servidor na rede local (para testes no celular)
```powershell
python manage.py runserver 0.0.0.0:8000
```

---

## Endpoints da API (`/api/v1/`)

### Autenticação JWT (`/api/v1/auth/`)
* `POST /api/v1/auth/register/` — cria conta de produtor (e automaticamente sua fazenda inicial, aceitando `latitude`/`longitude` opcionais).
* `POST /api/v1/auth/token/` — login por `email` e `password`, retornando `access`, `refresh` e `farm` (incluindo `is_superuser`, `is_staff`, `is_researcher`).
* `POST /api/v1/auth/token/refresh/` — renova o `access` token.
* `GET /api/v1/auth/me/` — perfil da conta autenticada (com `is_superuser` e `is_researcher`).

### Fazendas, Rebanhos e Animais (Fase 2 — escopo do usuário autenticado)
* `GET / POST /api/v1/farms/` — lista as fazendas do usuário (com `latitude`, `longitude`, `herds_count`, `animals_count` e `herds` resumidos com `herd_type`, `herd_type_display` e `animals_count`) e cria nova fazenda.
* `GET / PATCH / PUT / DELETE /api/v1/farms/<uuid:pk>/` — detalhe, edição (incluindo coordenadas) e remoção.
* `GET / POST /api/v1/farms/<uuid:farm_id>/herds/` — lista ou cria rebanho dentro da fazenda.
* `GET / POST /api/v1/herds/` *(suporta `?farm=<uuid>`)* e `GET / PATCH / DELETE /api/v1/herds/<uuid:pk>/`.
  * Valores padronizados de `herd_type`: `caprinos`, `ovinos`, `corte`, `leite`, `misto`, `bovinos`.
* `GET / POST /api/v1/herds/<uuid:herd_id>/animals/` — lista ou cadastra animal no rebanho.
* `GET / POST /api/v1/animals/` *(suporta `?herd=<uuid>` e `?farm=<uuid>`)* e `GET / PATCH / DELETE /api/v1/animals/<uuid:pk>/`.

### Inferências Biométricas (`/api/v1/inferences/`)
* `POST /api/v1/inferences/` (`multipart/form-data`): aceita `image` ou `file`, além dos opcionais `distance_cm`, `conf_threshold`, `imgsz`, `animal_id` e `farm_id`.
* `GET /api/v1/inferences/` *(filtros opcionais `?animal_id=<uuid>&farm_id=<uuid>`)*.
* `GET /api/v1/inferences/<uuid:pk>/`.

---

## Scripts CLI & Testes

```powershell
# Testes automatizados (Fase 1 + Fase 2 + inferência real YOLO)
python manage.py test -v 2

# CLI original preservada
python main.py --image inputs/006-dist180-v5.jpg --test-gt dados_biometria.json
```
