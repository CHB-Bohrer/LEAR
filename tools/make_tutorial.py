#!/usr/bin/env python3
"""Build a narrated tutorial movie from a plain-text scene file.

  python tools/make_tutorial.py tutorials/01_polymer_scaling.yaml
  python tools/make_tutorial.py --all

A tutorial is a list of scenes; each has narration (`say`) and one visual:
  image: path to a PNG            (e.g. a validation figure)
  code:  {file: path, lines: [a, b]}
  bullets: [..]
Output: tutorials/out/<name>.mp4 and <name>.srt (captions).

Cost: an assistant only ever edits the scene text. Slides, voice and video are
made on this machine (or by GitHub), and every scene is cached by content, so
changing one scene re-renders one scene.

Voice (first that works): Kokoro `af_heart` (free, runs on this machine, no text
leaves it; the same voice as the other tutorials) -> edge-tts (Microsoft online
voices, which the owner found too synthetic) -> silent placeholder.
Kokoro needs `pip install kokoro-onnx soundfile` and two model files
(kokoro-v1.0.onnx, voices-v1.0.bin). They are looked for in $KOKORO_MODEL_DIR, in
`kokoro_dir` of local_paths.yaml, in ~/kokoro_tmp/model and in tutorials/.cache;
`--download-voice` fetches them once (350 MB, checksums verified) into the cache.
Another voice, in the YAML:  `voice: am_michael`  (Kokoro)  or
`voice: en-US-AndrewMultilingualNeural`  (edge-tts).
"""
import argparse, asyncio, hashlib, json, os, pathlib, subprocess, sys, textwrap, urllib.request
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "tutorials" / "out"
CACHE = ROOT / "tutorials" / ".cache"
W, H, FPS, PAD = 1920, 1080, 30, 0.6
BG, FG, ACCENT = "#fbfaf7", "#1b1b1f", "#bb0000"


def sh(*cmd):
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def finish(tmp, dst):
    os.replace(tmp, dst)  # only a completed file gets the real name
    return dst


# ---------- slides ----------
def render_slide(scene, title, n, total, dst):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    fig.text(0.05, 0.90, scene.get("title", title), fontsize=40, weight="bold", color=FG, va="center")
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.84, 0.84], color=ACCENT, lw=3))
    fig.text(0.95, 0.04, f"{n} / {total}", fontsize=16, color="#888", ha="right")
    fig.text(0.05, 0.04, title, fontsize=16, color="#888")
    if "image" in scene:
        ax = fig.add_axes([0.06, 0.10, 0.88, 0.70])
        ax.imshow(mpimg.imread(ROOT / scene["image"]))
        ax.axis("off")
    elif "code" in scene:
        c = scene["code"]
        lines = (ROOT / c["file"]).read_text().splitlines()
        a, b = c.get("lines", [1, min(len(lines), 22)])
        body = "\n".join(l[:95] for l in lines[a - 1:b])
        fig.text(0.05, 0.80, c["file"], fontsize=18, color=ACCENT, family="monospace", va="top")
        fig.text(0.05, 0.75, body, fontsize=min(22, int(600 / max(b - a + 1, 1))),
                 family="monospace", color=FG, va="top", linespacing=1.4)
    else:
        y = 0.74
        for item in scene.get("bullets", []):
            wrapped = textwrap.fill(str(item), 62)
            fig.text(0.07, y, "•", fontsize=34, color=ACCENT, va="top")
            fig.text(0.10, y, wrapped, fontsize=34, color=FG, va="top", linespacing=1.3)
            y -= 0.075 * (wrapped.count("\n") + 1) + 0.035
    tmp = dst.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=100, facecolor=BG)
    plt.close(fig)
    return finish(tmp, dst)


# ---------- voice ----------
def tts_edge(text, voice, dst):
    import edge_tts
    asyncio.run(edge_tts.Communicate(text, voice).save(str(dst)))


KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
KOKORO_FILES = {"kokoro-v1.0.onnx": "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
                "voices-v1.0.bin": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"}
DOWNLOAD_VOICE = False
_kokoro = None


def kokoro_model_dir():
    """The folder holding the two Kokoro model files, or None."""
    places = [os.environ.get("KOKORO_MODEL_DIR")]
    if (ROOT / "local_paths.yaml").exists():   # per-computer locations; absent on a fresh clone and on GitHub
        try:
            sys.path.insert(0, str(ROOT / "tools"))
            import paths
            k = paths.load().get("kokoro_dir")
            places += [pathlib.Path(k) / "model", k] if k else []
        except (Exception, SystemExit):         # paths.load() exits when the file is incomplete: not a reason to stop here
            pass
    places += [pathlib.Path.home() / "kokoro_tmp" / "model", CACHE / "kokoro-model"]
    for p in places:
        if p and all((pathlib.Path(p) / f).exists() for f in KOKORO_FILES):
            return pathlib.Path(p)
    if not DOWNLOAD_VOICE:
        return None
    dst = CACHE / "kokoro-model"
    dst.mkdir(parents=True, exist_ok=True)
    for name, sha in KOKORO_FILES.items():
        tmp = dst / ("tmp-" + name)
        print(f"  downloading {name} ...", flush=True)
        urllib.request.urlretrieve(KOKORO_URL + name, tmp)
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            tmp.unlink()
            raise RuntimeError(f"{name}: checksum does not match; not used")
        finish(tmp, dst / name)
    return dst


def tts_kokoro(text, voice, dst):
    global _kokoro
    import soundfile as sf
    from kokoro_onnx import Kokoro
    if _kokoro is None:
        d = kokoro_model_dir()
        if d is None:
            raise FileNotFoundError("Kokoro model files not found (see the top of this file, or pass --download-voice)")
        _kokoro = Kokoro(str(d / "kokoro-v1.0.onnx"), str(d / "voices-v1.0.bin"))
    audio, sr = _kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
    sf.write(str(dst), audio, sr, subtype="FLOAT")   # float: a few peaks exceed full scale; the limiter below handles them


def tts_silent(text, voice, dst):
    secs = max(2.0, len(text.split()) / 2.6)
    sh("ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", secs, dst)


BACKENDS = {"kokoro": (tts_kokoro, ".wav", "af_heart"),
            "edge": (tts_edge, ".mp3", "en-US-AndrewMultilingualNeural"),
            "silent": (tts_silent, ".wav", "none")}


def speak(text, cfg, stem):
    """Return (audio path, backend used). Cached per backend, text and voice."""
    order = ["kokoro", "edge", "silent"]
    if cfg.get("backend"):
        order = [cfg["backend"]]
    elif cfg.get("voice") and "Neural" in cfg["voice"]:      # a Microsoft voice name: start with edge-tts
        order = ["edge", "kokoro", "silent"]
    for name in order:
        fn, ext, default_voice = BACKENDS[name]
        voice = cfg.get("voice") if name == order[0] and cfg.get("voice") else default_voice
        dst = CACHE / f"{stem}-{key(name, voice, text)}{ext}"
        if dst.exists():
            return dst, name
        tmp = dst.with_name("tmp-" + dst.name)
        try:
            fn(text, voice, tmp)
            return finish(tmp, dst), name
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if name == order[-1]:
                raise
            print(f"  voice '{name}' unavailable ({type(e).__name__}); trying next")


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def stamp(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


# ---------- build ----------
def build(path):
    spec = yaml.safe_load(path.read_text())
    name, title, scenes = path.stem, spec["title"], spec["scenes"]
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    cfg = {"voice": spec.get("voice"), "backend": spec.get("backend")}
    vids, wavs, srt, t, used, rebuilt, live = [], [], [], 0.0, set(), 0, set()

    for i, sc in enumerate(scenes, 1):
        say = " ".join(sc["say"].split())
        raw, backend = speak(say, cfg, f"{name}-{i:02d}")
        used.add(backend)
        dur = round((duration(raw) + PAD) * FPS) / FPS

        deps = [sc.get("title"), title, i, len(scenes), sc.get("bullets")]
        if "image" in sc:
            deps.append(hashlib.sha1((ROOT / sc["image"]).read_bytes()).hexdigest())
        if "code" in sc:
            deps += [sc["code"], hashlib.sha1((ROOT / sc["code"]["file"]).read_bytes()).hexdigest()]
        k = key(deps, dur, raw.name)
        vid, wav = CACHE / f"{name}-{i:02d}-{k}.mp4", CACHE / f"{name}-{i:02d}-{k}.wav"
        if not (vid.exists() and wav.exists()):
            rebuilt += 1
            png = render_slide(sc, title, i, len(scenes), CACHE / f"{name}-{i:02d}-{k}.png")
            tmp = vid.with_name("tmp-" + vid.name)
            sh("ffmpeg", "-y", "-framerate", FPS, "-i", png, "-vf",
               f"format=yuv420p,loop=-1:1,trim=duration={dur}", "-c:v", "libx264", "-crf", 18,
               "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", FPS, tmp)
            finish(tmp, vid)
            tmpw = wav.with_name("tmp-" + wav.name)
            sh("ffmpeg", "-y", "-i", raw, "-af", "alimiter=limit=0.89:attack=3:release=50:level=disabled,apad",
               "-t", dur, "-ar", 44100, "-ac", 1, tmpw)
            finish(tmpw, wav)
        vids.append(vid); wavs.append(wav)
        live |= {raw.name, vid.name, wav.name, f"{name}-{i:02d}-{k}.png"}
        srt.append(f"{i}\n{stamp(t)} --> {stamp(t + dur - PAD)}\n{textwrap.fill(say, 80)}\n")
        t += dur

    vl, al = CACHE / f"{name}.v.txt", CACHE / f"{name}.a.txt"
    vl.write_text("".join(f"file '{v.name}'\n" for v in vids))
    al.write_text("".join(f"file '{a.name}'\n" for a in wavs))
    silent, track = CACHE / f"{name}.silent.mp4", CACHE / f"{name}.track.wav"
    sh("ffmpeg", "-y", "-f", "concat", "-safe", 0, "-i", vl, "-c", "copy", silent)
    sh("ffmpeg", "-y", "-f", "concat", "-safe", 0, "-i", al, "-c", "copy", track)
    tmp = OUT / f"tmp-{name}.mp4"
    sh("ffmpeg", "-y", "-i", silent, "-i", track, "-map", "0:v", "-map", "1:a",
       "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", tmp)
    finish(tmp, OUT / f"{name}.mp4")
    (OUT / f"{name}.srt").write_text("\n".join(srt))
    for old in CACHE.glob(f"{name}-[0-9][0-9]-*"):  # drop superseded scene files
        if old.name not in live:
            old.unlink()
    note = "  ** SILENT placeholder: no voice backend worked (see the top of tools/make_tutorial.py) **" if "silent" in used else ""
    print(f"{name}.mp4  {t:.0f}s, {len(scenes)} scenes, {rebuilt} re-rendered, voice: {'/'.join(sorted(used))}{note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--download-voice", action="store_true",
                    help="fetch the Kokoro model files (350 MB, checksums verified) if they are not on this machine")
    a = ap.parse_args()
    global DOWNLOAD_VOICE
    DOWNLOAD_VOICE = a.download_voice
    files = sorted((ROOT / "tutorials").glob("*.yaml")) if a.all else [pathlib.Path(f).resolve() for f in a.files]
    if not files:
        sys.exit("No tutorial files given.")
    for f in files:
        build(f)


if __name__ == "__main__":
    main()
