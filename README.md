# PhotoCraft Companion — AI Plugins (Face Restoration + AI Noise Reduction)

Ce dépôt contient le **code source modifié** de PhotoCraft Companion v2.2.6 nécessaire pour faire fonctionner les deux plugins IA :

- **AI Face Restoration (GFPGAN)** — `ai.photocraft.plugins.face_restoration`
- **AI Noise Reduction (SCUNet)** — `ai.photocraft.plugins.noise_reduction`

Ces modifications sont **requises** pour que les plugins fonctionnent. Le Companion d'origine (v2.2.6 non modifié) ne reconnaît pas les tâches `face_restoration` et `noise_reduction`.

---

## 1. Fichiers modifiés

| Fichier | Rôle |
|---------|------|
| `crates/core_contracts/src/plugin/pipeline.rs` | Ajout des variants `AiTask::FaceRestoration` et `AiTask::NoiseReduction` + champs optionnels `face_*` et `noise_reduction_strength` |
| `crates/core_contracts/src/plugin/tests.rs` | Tests de désérialisation des nouveaux variants et champs |
| `crates/ai_engine/src/lib.rs` | Déclaration des modules `face_restoration` et `noise_reduction` |
| `crates/ai_engine/src/face_restoration.rs` | Moteur GFPGAN : détection YuNet, alignement par landmarks, inférence ONNX, masque facial, feathering, color matching, collage |
| `crates/ai_engine/src/noise_reduction.rs` | Moteur SCUNet : padding symétrique (multiple de 64), inférence ONNX, mélange intensité 0–100 % |
| `crates/ai_engine/src/plugin_adapter.rs` | Routage des deux nouvelles tâches, résolution des modèles par rôle (`face_detector`, `face_restoration`, `noise_reduction`), sous-actions `all_faces` / `single_face` |
| `crates/ai_engine/src/tiling.rs` | Logs de session ONNX (DirectML/CPU) |
| `crates/plugin_validator/src/packager.rs` | Exclusion des fichiers `.onnx.data` (poids externes) des archives `.pcpl` |

---

## 2. Installation du Companion modifié

### Option A — Binaire compilé (recommandé)

Téléchargez le binaire compilé pour votre plateforme depuis le dossier `releases/` de ce dépôt :

| Plateforme | Fichier | Lien direct |
|------------|---------|-------------|
| Windows x64 | `photocraft-companion-windows-x64.exe` | https://raw.githubusercontent.com/mohvfx/photocraft-companion-ai-plugins/master/releases/windows/photocraft-companion-windows-x64.exe |
| macOS x86_64 | `photocraft-companion-macos-x64` | `releases/macos/` — à compiler (voir ci-dessous) |
| macOS ARM64 | `photocraft-companion-macos-arm64` | `releases/macos/` — à compiler (voir ci-dessous) |
| Linux x86_64 | `photocraft-companion-linux-x64` | https://raw.githubusercontent.com/mohvfx/photocraft-companion-ai-plugins/master/releases/linux/photocraft-companion-linux-x64 |

Remplacez votre `photocraft-companion` existant par le binaire téléchargé :

```powershell
# Windows
Copy-Item releases\windows\photocraft-companion-windows-x64.exe D:\PhotoCraft\photocraft-companion.exe -Force

# macOS / Linux
chmod +x releases/linux/photocraft-companion-linux-x64
cp releases/linux/photocraft-companion-linux-x64 /opt/photocraft/companion
# macOS : voir Option B (binaire non pré-compilé)
```

### Option B — Recompilation depuis les sources

Les fichiers de ce dépôt sont à intégrer dans un clone de [photocraft-companion](https://github.com/kobaltgit/photocraft-companion) v2.2.6 :

```powershell
# Dans le clone de photocraft-companion
Copy-Item <ce-depot>\crates\* crates\ -Recurse -Force
cargo build --release -p companion_app
```

Le binaire se trouve alors dans `target\release\photocraft-companion`.

Pour compiler pour une autre plateforme :

```bash
# macOS x86_64
rustup target add x86_64-apple-darwin
cargo build --release -p companion_app --target x86_64-apple-darwin

# macOS ARM64
rustup target add aarch64-apple-darwin
cargo build --release -p companion_app --target aarch64-apple-darwin

# Linux x86_64
rustup target add x86_64-unknown-linux-gnu
cargo build --release -p companion_app --target x86_64-unknown-linux-gnu
```

Les binaires produits se trouvent dans `target/<cible>/release/photocraft-companion`. Déposez-les ensuite dans le dossier `releases/<plateforme>/` de ce dépôt pour les partager.

---

## 3. Installation des plugins

Chaque plugin s'installe via son fichier `.pcpl` (poids ONNX exclus, téléchargés séparément).

### Face Restoration

```powershell
# Télécharger le .pcpl depuis https://github.com/mohvfx/photocraft-face-restoration
# Puis installer dans PhotoCraft Companion (gestionnaire de plugins)
```

Modèle requis (téléchargé automatiquement) :
- `gfpgan14-fp16.onnx` — SHA-256 `6b12e9428c2a0983b2726604f09c4eec9e2e250370c79946a31b139f9befc1ea`
- `yunet-2026may.onnx` — SHA-256 `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0`

### AI Noise Reduction

```powershell
# Télécharger le .pcpl depuis https://github.com/mohvfx/photocraft-ai-noise-reduction
# Puis installer dans PhotoCraft Companion (gestionnaire de plugins)
```

Modèle requis (téléchargé automatiquement) :
- `scunet_color_real_psnr.onnx` — SHA-256 `231be201ab413dbc999d7951caa9844846b93a12a40a41e037d6b5888ed4e88c`
- `scunet_color_real_psnr.onnx.data` — SHA-256 `98825ea1210b641c71e5f052f582c70c49fd44b35387ebe2c034268c17df3feb`

---

## 4. Fonctionnement

### AI Face Restoration

- Détecte les visages avec YuNet (5 landmarks)
- Aligne chaque visage sur un template 512×512
- Restaure via GFPGAN v1.4 (ONNX, CPU)
- Reprojette et fusionne avec masque facial elliptique + feathering
- **Intensité réglable** (0–100 %) via `face_intensity`
- **Tous les visages ou un seul** via `face_all_faces`
- **Respect de la sélection** via `face_selection_only`
- Nouvelle layer par défaut

### AI Noise Reduction

- Dénoisage SCUNet Color Real PSNR (ONNX, CPU)
- Dimensions doit être multiple de 64 (padding symétrique automatique sinon)
- **Force réglable** (0–100 %) via `noise_reduction_strength`
- Nouvelle layer par défaut

---

## 5. Licences

| Composant | Licence |
|-----------|---------|
| Code du Companion (ce dépôt) | MIT OR Apache-2.0 |
| GFPGAN | Apache-2.0 |
| Poids GFPGAN (FFHQ dérivé) | BY-NC-SA 4.0 — **usage non-commercial uniquement** |
| YuNet | MIT |
| SCUNet | Apache-2.0 |
| ONNX Runtime | MIT |

**Attention :** GFPGAN s'appuie sur FFHQ (BY-NC-SA 4.0). L'usage est réservé à un usage personnel/non-commercial.

---

## 6. Limites connues

- DirectML non testé pour ces plugins (CPU uniquement validé)
- Tiling non implémenté (grandes images lentes sur CPU)
- GFPGAN optimisé pour les visages, pas pour le fond/image entière

---

## 7. Dépôts associés

- [photocraft-face-restoration](https://github.com/mohvfx/photocraft-face-restoration) — plugin `.pcpl` + manifeste
- [photocraft-ai-noise-reduction](https://github.com/mohvfx/photocraft-ai-noise-reduction) — plugin `.pcpl` + manifeste