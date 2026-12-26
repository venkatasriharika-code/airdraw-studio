"""Paint-style tool icons rendered at high resolution."""
from PIL import Image, ImageDraw
from airdraw.ui.fill_icon import bucket_image


def tool_icon(name, size=24, color='#f3f5fc'):
    if name == 'Fill':
        return bucket_image(size, color)
    k = 4
    im = Image.new('RGBA', (24*k, 24*k))
    d = ImageDraw.Draw(im)
    def pts(p): return [(round(x*k), round(y*k)) for x,y in p]
    def line(p, width=1.5, fill=color):
        d.line(pts(p), fill=fill, width=round(width*k), joint='curve')
    def poly(p, fill=color): d.polygon(pts(p), fill=fill)
    if name == 'Pen':
        poly([(4,20),(6,13),(16,3),(21,8),(11,18)])
        line([(5,19),(9,15)], 1, '#6758db')
        line([(14,5),(19,10)], 1, '#6758db')
    elif name == 'Erase':
        poly([(3,15),(13,4),(21,11),(12,21),(8,21)])
        line([(7,11),(16,18)], 1.5, '#6758db')
        line([(3,22),(21,22)], 1)
    elif name == 'Pencil':
        poly([(3,21),(5,15),(16,4),(20,8),(9,19)])
        line([(7,16),(17,6)], 1, '#6758db')
        line([(3,21),(6,20)], 1)
    elif name == 'Marker':
        poly([(5,15),(14,4),(21,10),(12,19)])
        poly([(3,21),(5,16),(10,20)])
        line([(12,7),(19,13)], 1, '#6758db')
    elif name == 'Brush':
        poly([(9,13),(17,3),(21,3),(20,7),(13,16)])
        poly([(8,13),(14,17),(10,21),(3,21),(6,18)])
        line([(9,13),(14,17)], 1, '#6758db')
    return im.resize((size,size), Image.Resampling.LANCZOS)
