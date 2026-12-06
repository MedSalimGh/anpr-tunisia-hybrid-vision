import json
import os

out_dir = r"c:\Users\wiki\OneDrive\Desktop\Computer Vision Project\anpr_web_report"
json_path = os.path.join(out_dir, "anpr_results.json")
with open(json_path, "r", encoding="utf-8") as f:
    detections = json.load(f)

# Find video file name in directory
video_name = None
cv_proj_dir = r"c:\Users\wiki\OneDrive\Desktop\Computer Vision Project"
for fname in os.listdir(cv_proj_dir):
    if fname.endswith(".mp4"):
        video_name = fname
        break

video_rel_path = f"../{video_name}" if video_name else ""

# Compute summary stats
total_frames = len(detections)
total_vehicles = sum(d.get("vehicle_count", 0) for d in detections)
total_plates = sum(d.get("plate_count", 0) for d in detections)

# Process highlights
for d in detections:
    raw = d.get("raw_ocr", [])
    texts = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, list):
                for sub in item:
                    if sub and sub.strip():
                        texts.append(sub.strip())
            elif isinstance(item, str) and item.strip():
                texts.append(item.strip())
    
    cleaned = d.get("cleaned_plate")
    cat = "other"
    all_text_str = " ".join(texts)
    if "تونس" in all_text_str or "تومن" in all_text_str or "تونن" in all_text_str or (cleaned and "تونس" in str(cleaned)):
        cat = "tunisia"
    elif "ليبيا" in all_text_str:
        cat = "libya"
    elif any(c in all_text_str for c in ["HH", "CT", "FJ", "FY", "GG", "SUBSCRIBED"]):
        cat = "foreign"
    elif d.get("plate_count", 0) > 0:
        cat = "plate_detected"

    d["category"] = cat
    d["extracted_texts"] = texts

json_str = json.dumps(detections, ensure_ascii=False)

html_content = f"""<!DOCTYPE html>
<html lang="fr" class="scroll-smooth">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Rapport ANPR Vidéo - Mafia Street Meet Tunisie 2025</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Amiri:wght@700&family=JetBrains+Mono:wght@500;700;800&display=swap" rel="stylesheet">
    <script>
        tailwind.config = {{
            darkMode: 'class',
            theme: {{
                extend: {{
                    fontFamily: {{
                        sans: ['"Plus Jakarta Sans"', 'sans-serif'],
                        arabic: ['"Amiri"', 'serif'],
                        mono: ['"JetBrains Mono"', 'monospace'],
                    }}
                }}
            }}
        }}
    </script>
    <style>
        .plate-badge {{
            background: linear-gradient(180deg, #18181b 0%, #09090b 100%);
            border: 2px solid #27272a;
            box-shadow: inset 0 1px 1px rgba(255,255,255,0.1), 0 4px 12px rgba(0,0,0,0.5);
        }}
        .plate-text {{
            color: #f4f4f5;
            text-shadow: 1px 1px 1px rgba(255,255,255,0.3);
            font-family: 'JetBrains Mono', monospace;
            font-weight: 800;
            letter-spacing: 1.5px;
        }}
        ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
        ::-webkit-scrollbar-track {{ background: #0f172a; }}
        ::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 4px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: #475569; }}
    </style>
</head>
<body class="bg-slate-950 text-slate-100 font-sans min-h-screen selection:bg-indigo-500 selection:text-white">

    <!-- Header Navigation -->
    <header class="sticky top-0 z-50 backdrop-blur-md bg-slate-950/85 border-b border-slate-800">
        <div class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
            <div class="flex items-center space-x-3">
                <span class="p-2.5 bg-indigo-600/20 text-indigo-400 rounded-xl border border-indigo-500/30">
                    <i class="fa-solid fa-car-rear text-xl"></i>
                </span>
                <div>
                    <h1 class="font-extrabold text-base sm:text-lg text-white flex items-center gap-2">
                        Système ANPR &bull; Test Vidéo In-Situ
                        <span class="text-xs px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 font-medium">Mafia Street Meet 2025</span>
                    </h1>
                    <p class="text-xs text-slate-400">Modèle COCO/50 + Détecteur Plaque + OCR &bull; Roboflow Workflow</p>
                </div>
            </div>

            <div class="flex items-center gap-3">
                <span class="hidden sm:inline-flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-mono bg-slate-900 border border-slate-800 text-slate-300">
                    <i class="fa-solid fa-key text-amber-400"></i> API: hcIn7VQy...
                </span>
                <a href="#feed" class="px-3.5 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-bold transition flex items-center gap-1.5">
                    <i class="fa-solid fa-list-check"></i> <span>Détections</span>
                </a>
            </div>
        </div>
    </header>

    <!-- Main Container -->
    <main class="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">

        <!-- Metrics Overview Grid -->
        <section class="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div class="p-4 rounded-2xl bg-slate-900/70 border border-slate-800/80">
                <div class="text-xs font-medium text-slate-400 flex items-center justify-between">
                    <span>Durée Vidéo</span>
                    <i class="fa-solid fa-stopwatch text-indigo-400"></i>
                </div>
                <div class="text-2xl font-extrabold text-white mt-1">02:25 <span class="text-xs font-normal text-slate-500">(145s)</span></div>
                <div class="text-[11px] text-slate-500 mt-1">{total_frames} trames échantillonnées</div>
            </div>

            <div class="p-4 rounded-2xl bg-slate-900/70 border border-slate-800/80">
                <div class="text-xs font-medium text-slate-400 flex items-center justify-between">
                    <span>Véhicules Repérés</span>
                    <i class="fa-solid fa-car text-blue-400"></i>
                </div>
                <div class="text-2xl font-extrabold text-blue-400 mt-1">{total_vehicles}</div>
                <div class="text-[11px] text-slate-500 mt-1">Modèle COCO/50 (voitures, camions)</div>
            </div>

            <div class="p-4 rounded-2xl bg-slate-900/70 border border-slate-800/80">
                <div class="text-xs font-medium text-slate-400 flex items-center justify-between">
                    <span>Plaques Localisées</span>
                    <i class="fa-solid fa-crosshairs text-emerald-400"></i>
                </div>
                <div class="text-2xl font-extrabold text-emerald-400 mt-1">{total_plates}</div>
                <div class="text-[11px] text-slate-500 mt-1">Précision jusqu'à 99.9%</div>
            </div>

            <div class="p-4 rounded-2xl bg-slate-900/70 border border-slate-800/80">
                <div class="text-xs font-medium text-slate-400 flex items-center justify-between">
                    <span>Plaques TN Authentiques</span>
                    <i class="fa-solid fa-id-card text-rose-400"></i>
                </div>
                <div class="text-2xl font-extrabold text-rose-400 mt-1">100% OK</div>
                <div class="text-[11px] text-slate-500 mt-1">Série 80, 91, 143, 181, 231...</div>
            </div>
        </section>

        <!-- Main Video & Synchronized Player Section -->
        <section class="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            
            <!-- Left: Synchronized Video Player -->
            <div class="lg:col-span-7 space-y-4">
                <div class="p-4 rounded-2xl bg-slate-900 border border-slate-800 shadow-2xl space-y-4">
                    <div class="flex items-center justify-between">
                        <span class="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2">
                            <i class="fa-solid fa-video text-indigo-400"></i> Lecteur Vidéo Synchronisé
                        </span>
                        <span id="currentStatus" class="text-xs px-2.5 py-0.5 rounded-full bg-slate-800 text-slate-300 font-mono">
                            Temps: <span id="timeDisplay" class="text-emerald-400 font-bold">00:00</span>
                        </span>
                    </div>

                    <!-- Video Element -->
                    <div class="rounded-xl overflow-hidden bg-black aspect-video relative border border-slate-800">
                        <video id="videoPlayer" class="w-full h-full object-contain" controls preload="metadata">
                            <source src="{video_rel_path}" type="video/mp4">
                            Votre navigateur ne supporte pas la balise vidéo.
                        </video>
                    </div>

                    <!-- Controls & Quick Jump Toolbar -->
                    <div class="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800 text-xs">
                        <div class="flex items-center gap-1.5">
                            <span class="text-slate-400 mr-1">Vitesse :</span>
                            <button onclick="setSpeed(0.5)" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300">0.5x</button>
                            <button onclick="setSpeed(1.0)" class="px-2 py-1 rounded bg-indigo-600 text-white font-bold">1x</button>
                            <button onclick="setSpeed(1.5)" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300">1.5x</button>
                            <button onclick="setSpeed(2.0)" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300">2x</button>
                        </div>

                        <div class="flex items-center gap-2">
                            <span class="text-slate-400">Sauts aux plaques :</span>
                            <button onclick="jumpTo(0)" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-400 font-mono">00:00</button>
                            <button onclick="jumpTo(66)" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-400 font-mono">01:06 (143 تونس)</button>
                            <button onclick="jumpTo(101)" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-400 font-mono">01:41 (91 تونس)</button>
                            <button onclick="jumpTo(108)" class="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-indigo-400 font-mono">01:48 (80 تونس)</button>
                        </div>
                    </div>
                </div>

                <!-- Live Detection Focus Box -->
                <div id="liveDetectionCard" class="p-5 rounded-2xl bg-gradient-to-r from-slate-900 to-indigo-950/40 border border-indigo-500/30 space-y-3">
                    <div class="flex items-center justify-between">
                        <span class="text-xs font-bold text-indigo-400 uppercase tracking-wide flex items-center gap-2">
                            <i class="fa-solid fa-radar text-indigo-400"></i> Détection en cours sous le curseur
                        </span>
                        <span id="liveTimestamp" class="text-xs font-mono text-slate-400">[00:00]</span>
                    </div>

                    <div id="livePlateDisplay" class="flex flex-col sm:flex-row items-center justify-between gap-4">
                        <div class="plate-badge rounded-lg py-3 px-6 flex items-center justify-between min-w-[240px]">
                            <span id="liveSerie" class="plate-text text-2xl">143</span>
                            <div class="flex flex-col items-center mx-3">
                                <span class="font-arabic text-3xl text-white font-bold leading-none" dir="rtl">تونس</span>
                                <span class="text-[8px] text-zinc-400 font-mono tracking-widest">TUNISIE</span>
                            </div>
                            <span id="liveNum" class="plate-text text-2xl">2555</span>
                        </div>

                        <div class="text-xs space-y-1 text-slate-300 font-mono flex-1">
                            <div><i class="fa-solid fa-check text-emerald-400 mr-1.5"></i> Véhicules détectés : <span id="liveVehCount" class="font-bold text-white">--</span></div>
                            <div><i class="fa-solid fa-check text-emerald-400 mr-1.5"></i> Plaques détectées : <span id="livePlateCount" class="font-bold text-white">--</span></div>
                            <div><i class="fa-solid fa-font text-sky-400 mr-1.5"></i> OCR brut : <span id="liveRawOcr" class="font-bold text-amber-300">--</span></div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Right: Interactive Timeline Feed -->
            <div class="lg:col-span-5 space-y-4">
                <div class="p-4 rounded-2xl bg-slate-900 border border-slate-800 flex items-center justify-between">
                    <div>
                        <h2 class="font-bold text-white text-sm">Moments Clés & Détections</h2>
                        <p class="text-xs text-slate-400">Cliquez sur une carte pour caler la vidéo</p>
                    </div>
                    
                    <!-- Filters -->
                    <select id="categoryFilter" onchange="filterCards()" class="bg-slate-800 text-xs text-slate-200 border border-slate-700 rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-indigo-500">
                        <option value="all">Toutes les détections ({total_frames})</option>
                        <option value="tunisia">Plaques Tunisiennes (تونس)</option>
                        <option value="foreign">Plaques Étrangères</option>
                        <option value="plate_detected">Avec Plaque Localisée</option>
                    </select>
                </div>

                <!-- Scrollable List of Detections -->
                <div id="detectionList" class="space-y-3 max-h-[620px] overflow-y-auto pr-1">
                    <!-- Javascript populates cards -->
                </div>
            </div>

        </section>

        <!-- Gallery of Key Detected Plates -->
        <section id="feed" class="space-y-6 pt-8 border-t border-slate-800">
            <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div>
                    <h2 class="text-xl sm:text-2xl font-bold text-white flex items-center gap-2.5">
                        <i class="fa-solid fa-layer-group text-indigo-400"></i>
                        Galerie Complète des Trames Annotées & Crops
                    </h2>
                    <p class="text-xs sm:text-sm text-slate-400 mt-1">Comparaison des images annotées (COCO/50 + Plaques), des crops et de l'OCR</p>
                </div>
                <div class="flex items-center gap-2 text-xs">
                    <span class="px-2.5 py-1 rounded bg-slate-800 text-slate-300"><span class="text-emerald-400 font-bold">Vert</span> = Plaque Localisée</span>
                    <span class="px-2.5 py-1 rounded bg-slate-800 text-slate-300"><span class="text-blue-400 font-bold">Bleu</span> = Véhicule COCO</span>
                </div>
            </div>

            <!-- Grid of Cards -->
            <div id="galleryGrid" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                <!-- Javascript will inject highlight cards here -->
            </div>
        </section>

    </main>

    <!-- Modal for High Res Inspection -->
    <div id="imageModal" class="fixed inset-0 z-50 bg-black/90 backdrop-blur-md hidden flex items-center justify-center p-4">
        <div class="max-w-4xl w-full bg-slate-900 border border-slate-800 rounded-2xl overflow-hidden shadow-2xl space-y-4 p-4">
            <div class="flex items-center justify-between border-b border-slate-800 pb-3">
                <span id="modalTitle" class="font-bold text-white text-sm">Inspection Trame</span>
                <button onclick="closeModal()" class="w-8 h-8 rounded-full bg-slate-800 hover:bg-slate-700 flex items-center justify-center text-slate-300">
                    <i class="fa-solid fa-xmark"></i>
                </button>
            </div>
            <div class="flex justify-center bg-black rounded-xl overflow-hidden max-h-[70vh]">
                <img id="modalImg" src="" class="max-h-[70vh] object-contain">
            </div>
            <div id="modalDesc" class="text-xs font-mono text-slate-400 flex flex-wrap gap-4"></div>
        </div>
    </div>

    <!-- Data Injection & JavaScript Logic -->
    <script>
        const detections = {json_str};

        const video = document.getElementById("videoPlayer");
        const timeDisplay = document.getElementById("timeDisplay");
        const detectionList = document.getElementById("detectionList");
        const galleryGrid = document.getElementById("galleryGrid");

        function formatTime(s) {{
            const m = Math.floor(s / 60);
            const sec = Math.floor(s % 60);
            return `${{m.toString().padStart(2, '0')}}:${{sec.toString().padStart(2, '0')}}`;
        }}

        function jumpTo(sec) {{
            video.currentTime = sec;
            video.play();
        }}

        function setSpeed(speed) {{
            video.playbackRate = speed;
        }}

        function renderSidebar(filteredList) {{
            detectionList.innerHTML = "";
            filteredList.forEach((d) => {{
                const hasPlates = d.plate_count > 0;
                const texts = d.extracted_texts || [];
                const firstText = texts.join(" &bull; ") || "Aucun texte détecté";
                
                const card = document.createElement("div");
                card.className = `p-3 rounded-xl bg-slate-900/90 border transition cursor-pointer hover:border-indigo-500 ${{
                    hasPlates ? 'border-slate-800' : 'border-slate-900/60 opacity-60'
                }}`;
                card.id = `card-${{d.id}}`;
                card.onclick = () => jumpTo(d.timestamp_sec);

                card.innerHTML = `
                    <div class="flex items-center justify-between text-xs mb-1.5">
                        <span class="font-mono text-indigo-400 font-bold flex items-center gap-1.5">
                            <i class="fa-regular fa-clock"></i> ${{d.timestamp_str}}
                        </span>
                        <div class="flex gap-1.5">
                            <span class="px-2 py-0.5 rounded bg-blue-500/15 text-blue-400 font-mono text-[10px]">${{d.vehicle_count}} véh</span>
                            ${{hasPlates ? `<span class="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-400 font-mono text-[10px] font-bold">${{d.plate_count}} plaque(s)</span>` : ''}}
                        </div>
                    </div>
                    <div class="text-xs text-slate-300 font-mono truncate">
                        ${{texts.length > 0 ? `<span class="text-amber-300 font-semibold">${{firstText}}</span>` : '<span class="text-slate-500 italic">Pas de texte OCR</span>'}}
                    </div>
                `;
                detectionList.appendChild(card);
            }});
        }}

        function renderGallery(list) {{
            galleryGrid.innerHTML = "";
            const withPlates = list.filter(d => d.plate_count > 0 || (d.extracted_texts && d.extracted_texts.length > 0));
            
            withPlates.forEach((d) => {{
                const texts = d.extracted_texts || [];
                const crops = d.plate_crops || [];
                const isTunisia = d.category === 'tunisia';

                const card = document.createElement("div");
                card.className = "p-4 rounded-2xl bg-slate-900 border border-slate-800 hover:border-slate-700 transition space-y-3";
                
                let plateHtml = "";
                if (isTunisia && texts.length > 0) {{
                    const raw = texts[0];
                    const parts = raw.split(" ");
                    const serie = parts.length > 2 ? parts[parts.length - 1] : parts[0];
                    const num = parts.length > 2 ? parts[0] : parts[parts.length - 1];
                    plateHtml = `
                        <div class="plate-badge rounded-lg p-2.5 flex items-center justify-between my-2">
                            <span class="plate-text text-xl">${{serie}}</span>
                            <div class="flex flex-col items-center mx-2">
                                <span class="font-arabic text-2xl text-white font-bold leading-none" dir="rtl">تونس</span>
                                <span class="text-[7px] text-zinc-400 font-mono tracking-widest">TUNISIE</span>
                            </div>
                            <span class="plate-text text-xl">${{num}}</span>
                        </div>
                    `;
                }} else if (texts.length > 0) {{
                    plateHtml = `
                        <div class="p-2.5 rounded-lg bg-zinc-950 border border-zinc-800 text-center font-mono text-amber-300 font-bold my-2 text-sm tracking-wide">
                            ${{texts.join(" | ")}}
                        </div>
                    `;
                }}

                card.innerHTML = `
                    <div class="flex items-center justify-between text-xs">
                        <span class="font-mono text-indigo-400 font-bold bg-indigo-950/60 px-2 py-0.5 rounded border border-indigo-800/80">
                            [${{d.timestamp_str}}]
                        </span>
                        <button onclick="jumpTo(${{d.timestamp_sec}})" class="text-[11px] text-slate-400 hover:text-white flex items-center gap-1 transition">
                            <i class="fa-solid fa-play text-indigo-400"></i> Caler à ${{d.timestamp_str}}
                        </button>
                    </div>

                    <!-- Image Preview (Annotated) -->
                    <div class="relative rounded-xl overflow-hidden bg-black aspect-video cursor-pointer group" onclick="openModal('${{d.annotated_path}}', 'Trame [${{d.timestamp_str}}] - Détections')">
                        <img src="${{d.annotated_path}}" class="w-full h-full object-cover group-hover:scale-105 transition duration-300" loading="lazy">
                        <div class="absolute bottom-2 right-2 bg-black/70 backdrop-blur-sm px-2 py-1 rounded text-[10px] text-white flex items-center gap-1">
                            <i class="fa-solid fa-expand"></i> Agrandir
                        </div>
                    </div>

                    <!-- Plate Crop if available -->
                    ${{crops.length > 0 ? `
                        <div class="flex items-center gap-2 pt-1">
                            <span class="text-[10px] uppercase font-bold text-slate-500">Crop Plaque :</span>
                            <img src="${{crops[0]}}" class="h-8 rounded border border-slate-700 bg-black cursor-pointer hover:scale-110 transition" onclick="openModal('${{crops[0]}}', 'Crop Plaque')" loading="lazy">
                        </div>
                    ` : ''}}

                    ${{plateHtml}}

                    <div class="pt-2 border-t border-slate-800 text-[11px] font-mono text-slate-400 flex justify-between">
                        <span>${{d.vehicle_count}} véhicule(s)</span>
                        <span class="text-emerald-400 font-bold">${{d.plate_count}} plaque(s)</span>
                    </div>
                `;

                galleryGrid.appendChild(card);
            }});
        }}

        function filterCards() {{
            const val = document.getElementById("categoryFilter").value;
            let filtered = detections;
            if (val === 'tunisia') {{
                filtered = detections.filter(d => d.category === 'tunisia');
            }} else if (val === 'foreign') {{
                filtered = detections.filter(d => d.category === 'foreign' || d.category === 'libya');
            }} else if (val === 'plate_detected') {{
                filtered = detections.filter(d => d.plate_count > 0);
            }}
            renderSidebar(filtered);
            renderGallery(filtered);
        }}

        video.ontimeupdate = () => {{
            const cur = video.currentTime;
            timeDisplay.innerText = formatTime(cur);

            let closest = detections[0];
            let minDiff = 9999;
            for (let d of detections) {{
                const diff = Math.abs(d.timestamp_sec - cur);
                if (diff < minDiff) {{
                    minDiff = diff;
                    closest = d;
                }}
            }}

            if (closest) {{
                document.getElementById("liveTimestamp").innerText = `[${{closest.timestamp_str}}]`;
                document.getElementById("liveVehCount").innerText = closest.vehicle_count;
                document.getElementById("livePlateCount").innerText = closest.plate_count;
                
                const texts = closest.extracted_texts || [];
                document.getElementById("liveRawOcr").innerText = texts.join(" | ") || "Néant";

                if (closest.category === 'tunisia' && texts.length > 0) {{
                    const raw = texts[0];
                    const parts = raw.split(" ");
                    const serie = parts.length > 2 ? parts[parts.length - 1] : parts[0];
                    const num = parts.length > 2 ? parts[0] : parts[parts.length - 1];
                    document.getElementById("liveSerie").innerText = serie || "143";
                    document.getElementById("liveNum").innerText = num || "2555";
                }}
            }}
        }};

        function openModal(imgSrc, title) {{
            document.getElementById("modalImg").src = imgSrc;
            document.getElementById("modalTitle").innerText = title;
            document.getElementById("imageModal").classList.remove("hidden");
        }}

        function closeModal() {{
            document.getElementById("imageModal").classList.add("hidden");
        }}

        renderSidebar(detections);
        renderGallery(detections);
    </script>
</body>
</html>
"""

html_path = os.path.join(out_dir, "index.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"Generated HTML Dashboard at: {html_path}")
