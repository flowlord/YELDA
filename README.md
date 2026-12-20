# YELDA Super GUI

Branche NVIDIA pour une RTX A4500 ou une carte compatible CUDA FP16, NVDEC et NVENC HEVC. Les images sortent en PNG jusqu’à 16K dans l’interface. Les vidéos sortent en MKV HEVC 720p, 1080p (par défaut), 4K ou 8K avec copie audio, ou en 16K expérimental sur quatre pistes. La limite NVENC est de 8192 pixels par axe sur la carte ciblée. Le pilote peut imposer d’autres limites.

720p et 1080p fixent le côté le plus long à 1280 et 1920 pixels. En vertical 9:16, les sorties mesurent 720 × 1280 et 1080 × 1920.

## Installation Windows

1. Installer Python 3.11 64 bits avec Tcl/Tk et le lanceur Python, puis un pilote NVIDIA récent compatible CUDA 12.6.
2. Extraire le ZIP et double-cliquer sur **installation.bat** dans le dossier de YELDA. Le premier lancement crée .yelda-venv, installe PyTorch CUDA et les dépendances, puis vérifie un calcul FP16 sur le GPU avant d’ouvrir l’interface. Prévoir plusieurs Go de téléchargement.
3. Utiliser **installation.bat** à chaque lancement pour garder le même Python. Un double-clic direct sur yelda_gui.py peut utiliser un autre Python sans PyTorch.

Au lancement, installation.bat recherche FFmpeg et ffprobe avec HEVC NVENC et H.264 CUVID. Si nécessaire, il télécharge la distribution Windows Essentials de [Gyan](https://www.gyan.dev/ffmpeg/builds/), vérifie le SHA-256 publié et installe les deux exécutables dans .yelda-ffmpeg. Le PATH système reste inchangé. Si le téléchargement échoue, les images restent accessibles.

## Vidéo 16K expérimentale

Après confirmation, YELDA découpe chaque image en quatre zones et demande quatre sessions NVENC simultanées. Un fichier MKV contient les quatre pistes synchronisées dans l’ordre haut gauche, haut droite, bas gauche et bas droite. Pour une source 16:9, chaque piste mesure 7680 × 4320. Un lecteur standard affiche généralement un seul quadrant. Pour une vidéo directement lisible, choisir 8K ou 4K.

Exemple de recomposition avec mpv et décodage NVIDIA, sous réserve de ressources suffisantes pour quatre flux 8K simultanés.

```powershell
mpv --hwdec=nvdec-copy --hwdec-codecs=hevc --lavfi-complex="[vid1][vid2]hstack[top];[vid3][vid4]hstack[bottom];[top][bottom]vstack[vo]" "video_YELDA_16K.mkv"
```

Le premier agrandissement télécharge les poids officiels de [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) de Xintao Wang et collaborateurs. Un fichier local .pth x4 de confiance peut aussi être sélectionné. Les anciens exécutables Vulkan sont incompatibles. [Spandrel](https://github.com/chaiNNer-org/spandrel) charge les modèles. [FFmpeg](https://ffmpeg.org/) est installé séparément.

## Traitement

- CUDA 0 exécute le modèle en FP16 et le redimensionnement bicubique. Pour une réduction, seul le redimensionnement est nécessaire. Le mode Quality peut exécuter deux passes IA pour une image agrandie au-delà de ×4.
- Les tuiles démarrent à 768 pixels si plus de 14 Gio sont libres, sinon à 512. Une saturation pendant l’inférence réduit la taille sur le même GPU. Si le résultat complet ne tient pas en mémoire, le travail échoue.
- Pour la vidéo, le modèle reste chargé entre les segments. Le décodage du segment suivant chevauche le traitement en cours. Les profils Fast, Balanced et Quality utilisent NVENC p2, p4 et p7. Les segments terminés sont réutilisables après interruption avec les mêmes paramètres et le même chemin de sortie.
- Un décodeur matériel incompatible, une erreur CUDA ou un échec NVENC arrête le travail. Le processeur gère toujours l’interface, les fichiers, les transferts, les conversions de format, la cadence et l’assemblage. Il n’existe aucun mode de secours logiciel pour l’IA, la mise à l’échelle ou les codecs vidéo.

## Mesurer le débit sur la machine cible

Avec le Python de l’environnement virtuel, lancer un extrait puis comparer les images par seconde du journal et la mémoire affichée par `nvidia-smi -l 1`. Utiliser une source H.264 ou HEVC 1080p. Pour comparer les tuiles, répéter avec `--tile 512` puis `--tile 768`, dans des dossiers de travail distincts.

```powershell
.\.yelda-venv\Scripts\python.exe -m unittest -v
.\.yelda-venv\Scripts\python.exe upscale_video_16k.py input.mp4 --long-edge 3840 --max-frames 60 --chunk-frames 12
```
