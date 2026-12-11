# RÈGLES CRITIQUES DU PROJET — musescore-omr-importer (AGENTS.MD)

## 1. ORCHESTRATION, FRUGALITÉ & PLAYBOOKS
* **One-Agent First + Playbooks :** Exécuter directement les tâches courtes (< 3 fichiers) et s'auto-vérifier via les commandes déterministes (`pytest`, `./test_worker.sh`, validation QML MuseScore 4).
* **Effort avant reviewer :** Ne jamais chaîner un reviewer systématique sur chaque tool call. S'appuyer sur les gates déterministes (hooks 0-token + tests) et monter l'effort du modèle principal avant d'ajouter un sous-agent.
* **Context Handoff borné (< 400 tokens) :** Si une délégation `invoke_subagent` est nécessaire, transmettre les faits déjà collectés (chemins exacts, extraits, sorties de commandes) pour éviter les doubles lookups.
* **Budget Skills JIT :** Tout `SKILL.md` reste un index compact (< 150 lignes) incluant une section `Definition of Done`.
* **Immutabilité Agile :** Ne jamais modifier un Sprint clôturé ; toute évolution passe par une nouvelle US en Sprint N+1.

## 2. ARCHITECTURE & STANDARDS DE CODE
* **Python 3.11+ typé :** Utiliser exclusivement le `.venv` local du plugin. Typage complet obligatoire.
* **Many Small Files (< 250 lignes) :** Scinder tout module Python dépassant 250 lignes (`omr_worker.py`, `omr_engines/*.py`).
* **Architecture OMR modulaire :** Chaque moteur (`homr`, `oemer`, `audiveris`) implémente l'interface `OmrEngine` dans `omr_engines/`.
* **Chemins sûrs macOS :** Gérer les espaces, accents et URLs `file://` sans injection shell.
* **Zéro secret & zéro réseau inutile :** Inférence OMR 100% locale après téléchargement des poids.

## 3. TDD & DEFINITION OF DONE
* **Tests unitaires hermétiques :** Couvrir parsing CLI, rendu PDF, sélection de moteur, nettoyage temporaire et statut JSON sans appel réseau ni inférence lourde (mocks).
* **Validation CLI réelle :** Vérifier `./test_worker.sh` sur un fichier de test et confirmer un `.musicxml` valide (`<score-partwise>` ou `<score-timewise>`).
* **Validation QML MuseScore 4 :** Vérifier le chargement QML sans erreur d'import avec `/Applications/MuseScore 4.app/Contents/MacOS/mscore`.
