import subprocess
from render import SEGMENTS
A = "assets/"
parts, labels = [], []
n = len(SEGMENTS)
parts.append(f"[0:a]asplit={n}" + "".join(f"[n{i}]" for i in range(n)))
for i, (s, e, off) in enumerate(SEGMENTS):
    d = int(round((s + off) * 1000))
    parts.append(f"[n{i}]atrim={s}:{e},asetpts=PTS-STARTPTS,afade=t=in:d=0.01,"
                 f"afade=t=out:st={e - s - 0.015:.3f}:d=0.015,adelay={d}|{d}[s{i}]")
parts.append("".join(f"[s{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0,volume=1.15[voz]")
parts.append("[voz]asplit=2[voz1][vozsc]")
# trilha: sobe antes do corte e corta seco no segundo 52
parts.append("[1:a]atrim=0:52,asetpts=PTS-STARTPTS,volume=0.42,"
             "volume='if(gt(t,48.8),1+0.9*(t-48.8)/3.2,1)':eval=frame,afade=t=out:st=51.985:d=0.015[mus0]")
parts.append("[mus0][vozsc]sidechaincompress=threshold=0.04:ratio=5:attack=15:release=350[mus]")
sfx = [(2, 0.00, 1.0), (3, 0.00, 0.85), (3, 14.0, 0.5), (4, 20.95, 0.9), (2, 36.75, 0.55)]
for j, (inp, t, v) in enumerate(sfx):
    d = int(t * 1000)
    parts.append(f"[{inp}:a]volume={v},adelay={d}|{d}[fx{j}]")
parts.append("[voz1][mus]" + "".join(f"[fx{j}]" for j in range(len(sfx)))
             + f"amix=inputs={2 + len(sfx)}:normalize=0,alimiter=limit=0.89,apad,atrim=0:55[out]")
cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", A + "narracao.mp3", "-i", A + "trilha.mp3",
       "-i", A + "sfx_subdrop.mp3", "-i", A + "sfx_madeira.mp3", "-i", A + "sfx_whoosh.mp3",
       "-filter_complex", ";".join(parts), "-map", "[out]", "-ar", "48000", "audio_mix.wav"]
subprocess.run(cmd, check=True)
