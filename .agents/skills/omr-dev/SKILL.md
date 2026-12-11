---
name: omr-dev
description: Playbook de développement et vérification pour le plugin MuseScore 4 OMR Importer (QML + worker Python homr).
---

# Playbook : MuseScore 4 OMR Importer

## Toolbox
- `omr_importer.qml` : interface MuseScore 4 (`requiresScore: false`, `QProcess` asynchrone + fallback JSON `FileIO`/`Timer`).
- `omr_worker.py` : point d'entrée CLI Python exécuté via `.venv/bin/python`.
- `omr_engines/` : moteurs OMR modulaires (`base.py`, `homr_engine.py`, `oemer_engine.py`, `audiveris_engine.py`, `registry.py`).
- `test_worker.sh` : validation CLI bout-en-bout hors MuseScore.
- `tests/` : tests unitaires hermétiques (`pytest`).

## Commandes Déterministes
1. Tests unitaires : `.venv/bin/pytest -q`
2. Validation worker CLI : `./test_worker.sh`
3. Vérification hook 0-token : `python3 -m py_compile omr_worker.py omr_engines/*.py`

## Definition of Done
- [ ] `.venv/bin/pytest -q` passe à 100% (tests nominaux + erreurs).
- [ ] `./test_worker.sh` produit un `.musicxml` valide (`<score-partwise>`).
- [ ] `omr_importer.qml` charge sans erreur d'import dans MuseScore 4 (`mscore`).
- [ ] Chaque fichier Python reste sous 250 lignes.
- [ ] Fiche projet synchronisée dans le Vault Second Brain (`wiki/projects/musescore-omr-importer.md`).
