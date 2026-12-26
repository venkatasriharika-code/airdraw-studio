"""Paint-bucket icon geometry shared by the desktop and hand toolbar."""
from PIL import Image, ImageDraw

# Coordinates in a 24 x 24 icon.
BUCKET = ((4, 9), (12, 3), (20, 11), (12, 18), (4, 9))
HANDLE = ((6, 7), (5, 4), (8, 2), (13, 6))
DROP = ((20, 14), (18, 18), (18, 20), (20, 22), (22, 20), (22, 18), (20, 14))
LEVEL = ((6, 10), (17, 10))


def bucket_image(size=20, color='#f3f5fc'):
    scale = 4
    image = Image.new('RGBA', (24 * scale, 24 * scale))
    draw = ImageDraw.Draw(image)
    def points(path):
        return [(x * scale, y * scale) for x, y in path]
    for path in (BUCKET, HANDLE, LEVEL):
        draw.line(points(path), fill=color, width=2*scale, joint='curve')
    draw.polygon(points(DROP), fill=color)
    return image.resize((size, size), Image.Resampling.LANCZOS)


def draw_bucket(canvas, cx, cy, size, color):
    def points(path):
        return [v for x, y in path for v in
                (cx + (x-12)*size/24, cy + (y-12)*size/24)]
    for path in (BUCKET, HANDLE, LEVEL):
        canvas.create_line(*points(path), fill=color, width=2, tags='air_toolbar')
    canvas.create_polygon(*points(DROP), fill=color, outline='', tags='air_toolbar')
