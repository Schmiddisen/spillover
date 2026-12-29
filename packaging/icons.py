"""Draws the icon in all its forms. Needs Pillow.

Run from the repository root: python3 packaging/icons.py
"""

from PIL import Image, ImageDraw

ASSETS = "crates/app/assets/"
FINE = 4  # drawn this many times larger, then reduced
COLORS = ["#f3be57", "#e25b45", "#589fe0", "#74c072"]  # vocals, drums, bass, other


def icon(n, simple=False):
    """A song that spills over the edge into its four stems."""
    s = n * FINE
    u = s / 64
    im = Image.new("RGBA", (s, s))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, s - 1, s - 1), 14 * u, "#5b6163")
    d.rounded_rectangle((1.2 * u, 1.2 * u, s - 1.2 * u, s - 1.2 * u), 13 * u, "#3d4243")
    edge = 3.5 * u if simple else 6 * u
    d.rounded_rectangle((edge, edge, s - edge, s - edge), 9.5 * u, "#191c1e")
    inside = Image.new("L", (s, s))
    ImageDraw.Draw(inside).rounded_rectangle((edge, edge, s - edge, s - edge), 9.5 * u, 255)
    art = Image.new("RGBA", (s, s), "#191c1e")
    d = ImageDraw.Draw(art)
    left, width = edge + 3 * u, (s - 2 * edge - 6 * u) / 4
    gap = (1.4 if simple else 1.1) * u
    for i, (color, end) in enumerate(zip(COLORS, (43, 53, 36, 47))):
        x0, x1 = left + i * width + gap, left + (i + 1) * width - gap
        r = (x1 - x0) / 2
        d.rounded_rectangle((x0, 10 * u, x1, end * u), r, color)
        if not simple:
            d.rounded_rectangle((x0 + r * 0.45, 24 * u, x0 + r * 0.8, (end - 5) * u), r * 0.2, "#ffffff55")
    # The song itself, whose lower edge sags between the drips.
    d.rectangle((0, 0, s, 20 * u), "#f2dfae")
    for i, color in enumerate(COLORS):
        x0, x1 = left + i * width + gap, left + (i + 1) * width - gap
        d.pieslice((x0, 20 * u - (x1 - x0) / 2, x1, 20 * u + (x1 - x0) / 2), 0, 180, "#f2dfae")
    if not simple:
        # Its waveform, in the ink of the meter.
        for i, h in enumerate((2, 4.5, 3, 6, 4, 7, 3.5, 5.5, 2.5, 6.5, 4, 5, 2.5)):
            x = (12.4 + i * 3.27) * u
            d.rounded_rectangle((x - 0.8 * u, (15 - h * 0.62) * u, x + 0.8 * u, (15 + h * 0.62) * u), 0.8 * u, "#27231d")
    im.paste(art, (0, 0), inside)
    return im.resize((n, n), Image.LANCZOS)


touch = Image.new("RGB", (180, 180), "#3d4243")
touch.paste(icon(180), mask=icon(180))
icon(512).save(ASSETS + "icon.png", optimize=True)
icon(128).save("docs/icon.png", optimize=True)
touch.save("docs/touch-icon.png", optimize=True)
icon(48, simple=True).save(ASSETS + "drag.png", optimize=True)
sizes = [16, 24, 32, 48, 64, 256]
images = [icon(n, simple=n < 64) for n in sizes]
images[-1].save(ASSETS + "spillover.ico", append_images=images[:-1], sizes=[(n, n) for n in sizes])

# For the macOS app, whose icons leave a margin.
mac = Image.new("RGBA", (1024, 1024))
mac.paste(icon(824), (100, 100))
mac.save("packaging/spillover.icns", append_images=[mac.resize((n, n), Image.LANCZOS) for n in (512, 256, 128, 64, 32)])
