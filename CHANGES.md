# Corrections de Khaoula (gate) — à copier par-dessus le projet

Précision du gate : 337/414 (81,4 %) -> 409/414 (98,8 %). Tests : 60 -> 72, tous verts.

| Fichier | Changement |
|---|---|
| src/cvdcheck/gate/clusters.py | nouvelle `select_categories` (seuil relatif à la surface colorée) ; `drop_blend_clusters` garde `chroma_min` en option (None par défaut) |
| src/cvdcheck/gate/config.py | `min_cluster_share` remplacé par `cluster_floor_share`, `min_category_share`, `min_category_fraction`, `detect_blend_max_share_ratio` |
| src/cvdcheck/gate/types.py | nouvelle raison `NO_COLOUR` (verdict NON_CHART) |
| src/cvdcheck/chart_detector.py | utilise `select_categories`, ratio 0.8, `n == 0 -> NO_COLOUR` ; n'utilise plus `chroma_min` dans le filtre de mélange |
| src/cvdcheck/extract.py | import dupliqué supprimé ; `chroma_min` du filtre de mélange seulement pour PNG (`lossy` = JPEG) |
| evaluation/evaluate_gate.py | `NO_COLOUR` -> "NON_CHART" |
| tests/ | `synthetic.py` (line_chart, jpeg_roundtrip), `test_chart_detector.py`, `test_clusters.py` (nouveau) |
| check_pipeline.py | nouveau (manquait dans le zip) |
| README.md | limites mises à jour avec les chiffres mesurés |
| results/gate.json, results/eval/summary.md | régénérés |
