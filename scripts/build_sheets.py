import cv2
import numpy as np
import os, time, subprocess
from concurrent.futures import ThreadPoolExecutor

FFMPEG = r"C:\Users\THIS PC\AppData\Local\CapCut\Apps\9.8.0.4213\ffmpeg.exe"
DIR = r"C:\Users\THIS PC\.gemini\antigravity\brain\b885f410-2945-4cc9-b5f5-3101de198b2c\scratch\super_hind"
VIDEO = os.path.join(DIR, "video.webm")
SHEET_DIR = os.path.join(DIR, "sheets")
os.makedirs(SHEET_DIR, exist_ok=True)

CHAPTERS = [
    (0, 728, "M1 First Strike"),
    (728, 1525, "M2 Crucial Intel"),
    (1525, 2229, "M3 Breakthrough"),
    (2229, 2763, "M4 Convoy"),
    (2763, 3625, "M5 Trackdown 1"),
    (3625, 4618, "M6 Trackdown 2"),
    (4618, 5158, "M7 Boiling Point"),
    (5158, 6048, "M8 Ocean of Flames"),
    (6048, 6693, "M9 Prisoner Ice 1"),
    (6693, 7424, "M10 Prisoner Ice 2"),
    (7424, 8349, "M11 Armageddon"),
    (8349, 9285, "M12 Final Conflict"),
]

def get_ch(sec):
    for s, e, title in CHAPTERS:
        if s <= sec < e:
            return title
    return "End"

def fmt_t(sec):
    sec = int(sec)
    return f"{sec//3600}:{(sec%3600)//60:02d}:{sec%60:02d}"

# MUST BE EVEN for yuv420p ffmpeg crop!
X0, Y0, CW, CH = 96, 348, 664, 128
frame_bytes = CW * CH * 3
FPS = 1.0  # 1 fps catches every dialogue box cleanly and fast

def detect_box_mask(c):
    top = c[34:37, 204:604]
    m = top.mean(axis=(0, 1))
    sd = top.std(axis=(0, 1)).max()
    if sd < 18 and 130 <= m[0] <= 235 and 150 <= m[1] <= 245 and 145 <= m[2] <= 240:
        bot = c[123:126, 144:644]
        bm = bot.mean(axis=(0, 1))
        bsd = bot.std(axis=(0, 1)).max()
        if bsd < 18 and 120 <= bm[0] <= 220 and 140 <= bm[1] <= 230 and 135 <= bm[2] <= 225:
            gray = cv2.cvtColor(c[38:118, 124:656], cv2.COLOR_BGR2GRAY)
            mask = gray < 105
            cnt = int(mask.sum())
            if cnt > 60:
                return True, mask, cnt
    return False, None, 0

def scan_chunk(chunk_id, start_s, dur_s):
    cmd = [
        FFMPEG, "-v", "error", "-threads", "2",
        "-ss", str(start_s), "-t", str(dur_s),
        "-i", VIDEO,
        "-vf", f"fps={FPS},crop={CW}:{CH}:{X0}:{Y0}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * 8)
    out = []

    def push_line(sec, crop, mask, cnt):
        if out:
            p_sec, p_crop, p_mask, p_cnt = out[-1]
            inter = int(np.logical_and(mask, p_mask).sum())
            union = int(np.logical_or(mask, p_mask).sum())
            iou = inter / union if union else 0.0
            if iou > 0.78:
                if cnt >= p_cnt:
                    out[-1] = (sec, crop.copy(), mask, cnt)
                return
            if (sec - p_sec) < 12.0 and p_cnt > 0 and (inter / p_cnt) > 0.75 and cnt > p_cnt:
                out[-1] = (sec, crop.copy(), mask, cnt)
                return
            if (sec - p_sec) < 12.0 and cnt > 0 and (inter / cnt) > 0.75 and cnt <= p_cnt:
                return
        out.append((sec, crop.copy(), mask, cnt))

    idx = 0
    while True:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        crop = np.frombuffer(raw, dtype=np.uint8).reshape((CH, CW, 3))
        sec = start_s + idx / FPS
        ok, mask, cnt = detect_box_mask(crop)
        if ok:
            push_line(sec, crop, mask, cnt)
        idx += 1
    proc.wait()
    print(f"  Chunk {chunk_id} ({fmt_t(start_s)}->{fmt_t(start_s+dur_s)}): {len(out)} lines", flush=True)
    return out

t0 = time.time()
print("Launching 4 parallel ffmpeg workers (even 664x128 crop @ 1fps)...", flush=True)
slices = [
    (1, 0, 2325),
    (2, 2320, 2325),
    (3, 4640, 2325),
    (4, 6960, 2330),
]
all_items = []
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(scan_chunk, cid, s, d) for cid, s, d in slices]
    for fut in futs:
        all_items.extend(fut.result())

all_items.sort(key=lambda x: x[0])

saved = []
for sec, crop, mask, cnt in all_items:
    if saved:
        p_sec, p_crop, p_mask, p_cnt = saved[-1]
        inter = int(np.logical_and(mask, p_mask).sum())
        union = int(np.logical_or(mask, p_mask).sum())
        if union and (inter / union) > 0.78:
            if cnt >= p_cnt:
                saved[-1] = (sec, crop, mask, cnt)
            continue
        if (sec - p_sec) < 8.0 and p_cnt > 0 and (inter / p_cnt) > 0.75 and cnt > p_cnt:
            saved[-1] = (sec, crop, mask, cnt)
            continue
    saved.append((sec, crop, mask, cnt))

print(f"All 4 chunks done in {time.time()-t0:.1f}s! Total unique dialogue lines: {len(saved)}", flush=True)

for f in os.listdir(SHEET_DIR):
    os.remove(os.path.join(SHEET_DIR, f))

# Render contact sheets: 2 cols x 18 rows = 36 dialogue lines per crisp sheet
COLS, ROWS = 2, 18
TW, TH = 580, 112
PAD = 6
per_sheet = COLS * ROWS
num_sheets = (len(saved) + per_sheet - 1) // per_sheet

for sidx in range(num_sheets):
    chunk = saved[sidx * per_sheet : (sidx + 1) * per_sheet]
    canvas = np.full((ROWS * (TH + PAD) + PAD, COLS * (TW + PAD) + PAD, 3), 25, dtype=np.uint8)
    for k, (sec, crop, _, _) in enumerate(chunk):
        r, c = divmod(k, COLS)
        x0 = PAD + c * (TW + PAD)
        y0 = PAD + r * (TH + PAD)
        tile = cv2.resize(crop, (TW, TH), interpolation=cv2.INTER_AREA)
        label = f"{fmt_t(sec)} {get_ch(sec)}"
        cv2.rectangle(tile, (TW - 215, 0), (TW, 22), (0, 0, 0), -1)
        cv2.putText(tile, label, (TW - 210, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        canvas[y0:y0+TH, x0:x0+TW] = tile
    out_p = os.path.join(SHEET_DIR, f"sheet_{sidx+1:02d}.png")
    cv2.imwrite(out_p, canvas)
    print(f"  {os.path.basename(out_p)}: {len(chunk)} lines ({fmt_t(chunk[0][0])} -> {fmt_t(chunk[-1][0])})", flush=True)

print(f"FINISHED in {time.time()-t0:.1f}s! Sheets={num_sheets}", flush=True)
