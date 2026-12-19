"""Four-panel Lunar Lander comparison. Run from the project folder.

Requires MoviePy 2.x, Pillow, NumPy (all installed with MoviePy).
"""
from pathlib import Path
from functools import lru_cache
import argparse
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1920, 1080
FPS = 50
ROOT = Path(__file__).resolve().parent
MODELS = [
    ("baseline",       "BASELINE",       172.75, 74.0,   "#60A5FA"),
    ("time_penalty",   "TIME PENALTY",   204.12, 84.0,   "#4ADE80"),
    ("reward_hacking", "REWARD HACKING",  43.59, 33.0,   "#F87171"),
    ("corrected",      "CORRECTED",      250.77, 95.67,  "#C084FC"),
]
POSITIONS = [(32, 102), (976, 102), (32, 552), (976, 552)]
PANEL_W, PANEL_H = 912, 438
VIDEO_W, VIDEO_H = 546, 364

BG = "#0F172A"
PANEL = "#1E293B"
MUTED = "#A9B8CB"
WHITE = "#F8FAFC"

@lru_cache(maxsize=None)
def font(size, bold=False):
    candidates = [
        Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu") /
        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    raise OSError("No usable font found. Install Arial or DejaVu Sans.")

def text(draw, x, y, value, size, color=WHITE, bold=False,
         max_width=None, center=False):
    """Draw the actual glyph bounding box at x,y, never clipping descenders."""
    while True:
        f = font(size, bold)
        l, t, r, b = draw.textbbox((0, 0), value, font=f)
        if max_width is None or r - l <= max_width:
            break
        size -= 1
        if size < 12:
            raise ValueError(f"Text does not fit: {value}")
    left = x - (r-l)/2 if center else x
    draw.text((round(left-l), round(y-t)), value, font=f, fill=color)

def make_background(episode):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(canvas)
    text(d, WIDTH/2, 17, "LUNAR LANDER | REWARD SHAPING",
         38, bold=True, center=True, max_width=1800)
    text(d, WIDTH/2, 64,
         f"PPO reinforcement learning  |  Same evaluation seed: {1000 + episode}",
         22, MUTED, center=True, max_width=1800)

    for (_, title, score, success, color), (x, y) in zip(MODELS, POSITIONS):
        d.rounded_rectangle((x, y, x+PANEL_W, y+PANEL_H),
                            radius=13, fill=PANEL)
        d.rounded_rectangle((x+18, y+15, x+24, y+43),
                            radius=3, fill=color)
        text(d, x+36, y+15, title, 31, color, bold=True, max_width=850)

        # Reserved gameplay viewport; no overlay text is placed here.
        vx, vy = x+18, y+58
        d.rectangle((vx, vy, vx+VIDEO_W-1, vy+VIDEO_H-1), fill="black")

        sx = x+588
        d.line((sx-14, y+63, sx-14, y+420), fill="#425269", width=1)
        text(d, sx, y+64, "MEAN GAME SCORE", 19, MUTED, bold=True, max_width=304)
        text(d, sx, y+96, f"{score:.2f}", 49, bold=True, max_width=304)
        text(d, sx, y+165, "SUCCESSFUL TERMINATION", 19, MUTED,
             bold=True, max_width=304)
        text(d, sx, y+197, f"{success:.1f}%", 49, color, bold=True, max_width=304)
        text(d, sx, y+263, "300 test episodes / model type", 17, MUTED,
             max_width=304)
        d.line((sx, y+300, x+PANEL_W-18, y+300), fill="#425269", width=1)
        text(d, sx, y+314, "PLAYBACK", 18, MUTED, bold=True, max_width=304)

    text(d, WIDTH/2, 1006,
         "12 trained models  |  12 million training steps  |  1,200 evaluation episodes",
         22, WHITE, center=True, max_width=1800)
    text(d, WIDTH/2, 1041,
         "Scores and rates: 3 training seeds per model type  |  Footage: training seed 42",
         18, MUTED, center=True, max_width=1800)
    return canvas

def paste_video(canvas, frame, x, y):
    im = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
    im.thumbnail((VIDEO_W, VIDEO_H), Image.Resampling.LANCZOS)
    # Use uniform scale even if the input footage is smaller than the viewport.
    scale = min(VIDEO_W/im.width, VIDEO_H/im.height)
    target = (max(1, round(im.width*scale)), max(1, round(im.height*scale)))
    if target != im.size:
        im = im.resize(target, Image.Resampling.LANCZOS)
    canvas.paste(im, (x+18+(VIDEO_W-im.width)//2,
                     y+58+(VIDEO_H-im.height)//2))

def draw_status(canvas, x, y, elapsed, duration, ended):
    d = ImageDraw.Draw(canvas)
    sx = x+588
    color = "#CBD5E1" if ended else "#F8FAFC"
    text(d, sx, y+344, "EPISODE ENDED" if ended else "IN PROGRESS",
         22, color, bold=True, max_width=304)
    text(d, sx, y+377, f"{min(elapsed, duration):.2f} s", 26,
         WHITE, max_width=304)
    # Status is not a success label; episode endings include failures and timeouts.

def main():
    from moviepy import VideoFileClip, VideoClip
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=0, choices=range(5))
    args = parser.parse_args()
    episode = args.episode

    output = ROOT / "videos" / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"comparison_episode_{episode}_fixed.mp4"

    clips = []
    final = None
    try:
        for folder, *_ in MODELS:
            matches = sorted((ROOT / "videos" / folder).glob(
                f"*-episode-{episode}.mp4"
            ))
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Expected exactly one episode {episode} MP4 in "
                    f"videos/{folder}; found {len(matches)}."
                )
            print(f"Loading: {matches[0]}")
            clips.append(VideoFileClip(str(matches[0]), audio=False))

        background = make_background(episode)
        # Sample the final available frame, not the exclusive clip end time.
        last_times = [
            max(0, (math.ceil(c.duration*c.fps - 1e-7)-1)/c.fps)
            for c in clips
        ]
        last_frames = [
            c.get_frame(min(t, max(0, c.duration-1e-6)))
            for c, t in zip(clips, last_times)
        ]
        duration = max(c.duration for c in clips) + 2.0

        def render_frame(t):
            canvas = background.copy()
            for c, last, last_t, (x, y) in zip(
                    clips, last_frames, last_times, POSITIONS):
                ended = t >= c.duration
                frame = last if ended else c.get_frame(min(t, last_t))
                paste_video(canvas, frame, x, y)
                draw_status(canvas, x, y, t, c.duration, ended)
            return np.asarray(canvas)

        final = VideoClip(frame_function=render_frame, duration=duration)
        # Save an inspection frame before spending time encoding.
        Image.fromarray(render_frame(min(2, duration/2))).save(
            output / f"comparison_episode_{episode}_fixed_preview.png"
        )
        final.write_videofile(
            str(destination), fps=FPS, codec="libx264", audio=False,
            preset="medium", threads=4,
            ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart"]
        )
        print(f"\nSaved: {destination}")
    finally:
        if final is not None:
            final.close()
        for c in clips:
            c.close()

if __name__ == "__main__":
    main()
