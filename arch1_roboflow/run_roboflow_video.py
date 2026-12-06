import os
import cv2
from inference_sdk import InferenceHTTPClient
from inference_sdk.webrtc import VideoFileSource, StreamConfig

# 1. Configuration
API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
if not API_KEY:
    raise SystemExit("Définissez la variable d'environnement ROBOFLOW_API_KEY avant l'exécution.")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_PATH = os.path.join(
    BASE_DIR,
    "data",
    "videos",
    "Le plus grand car meet de Tunisie – Mafia Street Meet 2025 Voitures rares & sensations fortes🇹🇳🔥.mp4",
)
OUTPUT_VIDEO_PATH = os.path.join(BASE_DIR, "outputs", "video_complete_annotated_anpr.mp4")

if not os.path.exists(VIDEO_PATH):
    raise SystemExit(f"Fichier vidéo introuvable : {VIDEO_PATH}")

# 2. Récupération des propriétés de la vidéo d'origine
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

print("=" * 60)
print(f"🎬 Vidéo Source : {width}x{height} à {fps:.1f} FPS ({total_frames} trames)")
print(f"💾 Vidéo Sortie Annotée : {OUTPUT_VIDEO_PATH}")
print("=" * 60)

# 3. Initialisation du VideoWriter pour enregistrer la vidéo complète
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

# 4. Connexion au Workflow Roboflow
client = InferenceHTTPClient.init(
    api_url="https://detect.roboflow.com",
    api_key=API_KEY,
)

config = StreamConfig(
    stream_output=["output_image"], # Récupère les frames avec les boîtes dessinées
    data_output=["vehicle_detections", "plate_detections", "cleaned_plate"],
    processing_timeout=3600,
)

# 5. Source vidéo avec traitement en mode batch accéléré
source = VideoFileSource(
    path=VIDEO_PATH,
    realtime_processing=False,  # Traitement aussi rapide que possible
    use_datachannel_frames=False # Optimisation bande passante WebRTC
)

session = client.webrtc.stream(
    source=source,
    workflow="tunisian-anpr-still-image-prototype-1795527634725",
    workspace="once-twice-workflow",
    image_input="image",
    config=config,
)

frame_count = 0

@session.on_frame
def on_frame(frame, metadata):
    global frame_count
    frame_count += 1
    
    # Redimensionnement si nécessaire pour correspondre au codec
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height))
    
    # Écriture de la frame annotée dans le fichier vidéo MP4
    out_writer.write(frame)
    
    if frame_count % 30 == 0:
        percent = (frame_count / total_frames) * 100 if total_frames > 0 else 0
        print(f"⚡ [{frame_count}/{total_frames} trames - {percent:.1f}%] Écriture en cours...")

@session.on_data()
def on_data(data, metadata):
    cleaned = data.get("cleaned_plate")
    if cleaned:
        print(f"  📍 [Trame {metadata.frame_id}] Plaque détectée : {cleaned}")

if __name__ == "__main__":
    try:
        print("\n🚀 Lancement du traitement et de l'enregistrement de la vidéo complète...")
        session.run()
    except KeyboardInterrupt:
        print("\nArrêt manuel demandé par l'utilisateur.")
    finally:
        out_writer.release()
        print(f"\n✅ Terminé ! Vidéo complète enregistrée : {os.path.abspath(OUTPUT_VIDEO_PATH)}")
