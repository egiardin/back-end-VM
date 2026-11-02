import asyncio

from folders import create_hotel_dir
from copie_site import copie_site
from scrap_site import scrape_site
from extract_contacts import extract_contacts
from r2_deploy import deploy_hotel
from r2_deploy import create_demo_url
from build_rag import generate_rag_file
from pathlib import Path

# ============================================================
# UN HÔTEL
# ============================================================
async def process_hotel(hotel, on_demo_deployed=None):

    nom = hotel["nom"]
    url = hotel["url"]
    code_postal = hotel["code_postal"]
    capacite_accueil = hotel["capacite_accueil"]


    print()
    print("========================================")
    print(f"HÔTEL : {nom}")
    print(f"URL   : {url}")
    print(f"CP    : {code_postal}")
    print(f"Capacité accueil : {capacite_accueil}")
    print("========================================")

    # --------------------------------------------------------
    # 1. DOSSIER
    # --------------------------------------------------------

    hotel_dir = create_hotel_dir(nom, code_postal, capacite_accueil)
    print(f"Dossier : {hotel_dir}")

    site_id = hotel_dir.name

    # --------------------------------------------------------
    # 2. SCREENSHOT ACCUEIL
    # --------------------------------------------------------

    print()
    print("1/3 - Capture de l'accueil")

    fichier_html = await copie_site(url, hotel_dir)


    # # --------------------------------------------------------
    # # 3. CONNAISSANCES
    # # --------------------------------------------------------

    # print()
    # print("2/3 - Création de connaissance.md")


    # scraping = await scrape_site(url, hotel_dir)

    # --------------------------------------------------------
    # 3. CONNAISSANCES & VECTORISATION
    # --------------------------------------------------------
    print()
    print("2/4 - Création des connaissances & vectorisation RAG")

    scraping = await scrape_site(url, hotel_dir)
    markdown_file = Path(scraping["knowledge_file"])

    # On transforme le .md en connaissance.json
    json_rag_file = hotel_dir / "connaissance.json"
    generate_rag_file(
        markdown_path=markdown_file, output_json_path=json_rag_file
    )

    # Optionnel : si tu ne veux même pas déployer le .md sur R2, tu peux le supprimer :
    # markdown_file.unlink()


    # --------------------------------------------------------
    # 4. CONTACTS
    # --------------------------------------------------------

    print()
    print("3/3 - Extraction des contacts")


    contacts = extract_contacts(hotel_dir, url)

    # --------------------------------------------------------
    # 4. CREATION URL DE LA DEMO
    # --------------------------------------------------------

    demo_url = create_demo_url(hotel_dir.parent.name, hotel_dir.name)

    # --------------------------------------------------------
    # 5. DEPLOYMENT
    # --------------------------------------------------------


    await asyncio.to_thread(deploy_hotel, hotel_dir)

    # Prépare le cache avant de déclarer la démo terminée.
    if on_demo_deployed is not None:
        print(
            "[CACHE] Préparation du cache du chatbot...",
            flush=True,
        )

        await on_demo_deployed(
            hotel_dir.parent.name,
            hotel_dir.name,
        )


    # --------------------------------------------------------
    # TERMINÉ
    # --------------------------------------------------------

    print()
    print("========================================")
    print(f"✓ TERMINÉ : {nom}")
    print("========================================")


    print(
        f"Démo : {fichier_html}"
    )


    print(
        "Connaissance : "
        f"{scraping['knowledge_file']}"
    )


    print(
        f"Emails : {contacts['emails']}"
    )


    print(
        f"Téléphones : {contacts['phones']}"
    )


    print()


    return { "nom": nom, "url": url, "hotel_dir": hotel_dir, "html": fichier_html, "knowledge_file": scraping["knowledge_file"], "contacts": contacts , "demo_url": demo_url, "site_id": site_id }

def normalize_url(url):

    url = str(url).strip()

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    return url

# ============================================================
# WORKFLOW
# ============================================================
async def start(hotels, on_hotel_finished=None, on_demo_deployed=None):
    import traceback
    from folders import slugify

    results = []

    for hotel in hotels:
        site_id = str(hotel.get("site_id") or "").strip()

        try:
            # Identifiant utilisable même si la création de démo échoue.
            if not site_id:
                site_id = "-".join([
                    slugify(str(hotel.get("nom", ""))),
                    slugify(str(hotel.get("code_postal", ""))),
                    slugify(str(hotel.get("capacite_accueil", ""))),
                ])

            hotel = dict(hotel)
            hotel["url"] = normalize_url(hotel["url"])

            resultat = await process_hotel(hotel, on_demo_deployed=on_demo_deployed)

            result_row = {
                "nom": hotel.get("nom", ""),
                "url": resultat["url"],
                "emails": resultat["contacts"]["emails"],
                "phones": resultat["contacts"]["phones"],
                "site_id": site_id or resultat["site_id"],
                "demo_url": resultat["demo_url"],
                "statut": "Terminé",
                "log": "",
            }

        except Exception:
            error_log = traceback.format_exc()
            print(error_log, flush=True)

            result_row = {
                "nom": hotel.get("nom", ""),
                "url": hotel.get("url", ""),
                "emails": [],
                "phones": [],
                "site_id": site_id,
                "demo_url": "",
                "statut": "Problème",
                "log": error_log,
            }

        results.append(result_row)

        # Attend l'envoi de cet hôtel avant de commencer le suivant.
        if on_hotel_finished is not None:
            try:
                await on_hotel_finished(result_row)
            except Exception:
                print(
                    "[WORKFLOW] Échec de transmission vers Google Sheets "
                    f"pour {result_row['nom']}",
                    flush=True,
                )
                traceback.print_exc()

    return results





