# YELDA Super GUI

Branche NVIDIA pour une RTX A4500 ou une carte compatible CUDA FP16, NVDEC et NVENC HEVC. Les images sortent en PNG jusqu’à 16K dans l’interface. Les vidéos sortent en MKV HEVC 4K ou 8K avec copie audio. La limite NVENC est de 8192 pixels par axe sur la carte ciblée. Le pilote peut imposer d’autres limites.

## Installation Windows

Installer Python 3.11 avec Tk, un pilote NVIDIA récent et une distribution FFmpeg avec ffprobe, les décodeurs CUVID et hevc_nvenc dans le PATH. Dans PowerShell, depuis le dépôt, utiliser par exemple les roues CUDA 12.6 ci-dessous ou choisir la version compatible avec le pilote sur [PyTorch](https://pytorch.org/get-started/locally/).

```powershell
py -3.11 -m venv .yelda-venv
.\.yelda-venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.yelda-venv\Scripts\python.exe -m pip install -r requirements.txt
.\.yelda-venv\Scripts\python.exe yelda_gui.py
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
