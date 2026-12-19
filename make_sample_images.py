"""Generate 5 synthetic screenshots in ./test_input/ for trying the organizer.

These are crude labelled placeholders (coloured cards with text), useful for
smoke-testing the pipeline — not representative of real screenshots.
Delete test_input/ when you no longer need it.
"""

from pathlib import Path

from PIL import Image, ImageDraw

SAMPLES = [
    ("screenshot_duolingo_001.png", (88, 204, 92), "Duolingo", "Lesson  Streak 45  XP"),
    ("screenshot_anime_001.png", (255, 160, 200), "Anime", "sakura city evening scene"),
    ("screenshot_mlbb_001.png", (40, 80, 200), "VICTORY", "Mobile Legends  MVP"),
    ("screenshot_meme_001.png", (245, 245, 245), "ME ON MONDAY", "vs  ME ON FRIDAY"),
    ("screenshot_001.png", (120, 120, 120), "Settings", "Wi-Fi  Bluetooth  Display"),
]


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "test_input"
    out_dir.mkdir(exist_ok=True)
    for filename, color, line1, line2 in SAMPLES:
        img = Image.new("RGB", (640, 400), color)
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 620, 380], outline="white", width=4)
        draw.text((60, 140), line1, fill="white" if color != (245, 245, 245) else "black")
        draw.text((60, 220), line2, fill="white" if color != (245, 245, 245) else "black")
        img.save(out_dir / filename)
        print(f"wrote {out_dir / filename}")
    print("\nTry:  python organize.py test_input --backend mock -o demo_sorted")


if __name__ == "__main__":
    main()
