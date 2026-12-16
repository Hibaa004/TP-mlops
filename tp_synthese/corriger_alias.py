from mlflow import MlflowClient

client = MlflowClient(
    tracking_uri="http://127.0.0.1:5000"
)

model_name = "medicament-generique"

models = client.search_registered_models()
model_exists = any(m.name == model_name for m in models)

if not model_exists:
    print("ERREUR : modèle introuvable dans le registre.")
else:
    versions = client.search_model_versions(
        "name='medicament-generique'"
    )

    for v in versions:
        print(
            "Version :", v.version,
            "| Statut :", v.status,
            "| Alias :", v.aliases
        )

    versions = list(versions)

    if not versions:
        print("ERREUR : aucune version enregistrée.")
    else:
        selected = max(versions, key=lambda v: int(v.version))
        client.set_registered_model_alias(
            model_name, "production", selected.version
        )
        print(
            "Alias production attribué à la version",
            selected.version
        )
