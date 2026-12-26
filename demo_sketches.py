"""Offline example sketches drawn on a white BGR canvas."""
import math
import cv2
import numpy as np


def animate(image, count=16, size=640):
    """Return a looping local zoom/pan preview as BGR frames."""
    if image is None or image.ndim != 3 or count < 2 or size < 1:
        raise ValueError('Expected a color image and valid frame settings')
    base = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    center = (size / 2, size / 2)
    frames = []
    for i in range(count):
        phase = 2 * math.pi * i / count
        scale = 1 + .06 * (1 - math.cos(phase)) / 2
        matrix = cv2.getRotationMatrix2D(center, 0, scale)
        matrix[0, 2] += size * .008 * math.sin(phase)
        frames.append(cv2.warpAffine(base, matrix, (size, size),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(255, 255, 255)))
    return frames


def make_sample(name, size=1024):
    image = np.full((size, size, 3), 255, np.uint8)
    ink = (45, 39, 35)
    green = (75, 155, 72)
    yellow = (40, 196, 248)
    blue = (215, 155, 70)
    def pt(x, y):
        return (round(x * size / 1024), round(y * size / 1024))
    def line(a, b, color=ink, width=8):
        cv2.line(image, pt(*a), pt(*b), color, max(1, round(width*size/1024)), cv2.LINE_AA)
    def polygon(points, color):
        p = np.array([pt(*v) for v in points], np.int32)
        cv2.fillPoly(image, [p], color, cv2.LINE_AA)
        cv2.polylines(image, [p], True, ink, max(1, round(7*size/1024)), cv2.LINE_AA)
    def ellipse(center, axes, angle, color):
        a = pt(*axes)
        cv2.ellipse(image, pt(*center), a, angle, 0, 360, color, -1, cv2.LINE_AA)
        cv2.ellipse(image, pt(*center), a, angle, 0, 360, ink, max(1, round(6*size/1024)), cv2.LINE_AA)
    if name == 'Sunflower':
        line((512, 420), (512, 865), green, 22)
        polygon([(505,710),(400,650),(310,670),(380,735),(505,750)], green)
        polygon([(520,780),(630,698),(725,702),(652,785),(520,808)], green)
        for i in range(14):
            angle = i * 360 / 14
            r = math.radians(angle)
            ellipse((512+155*math.cos(r), 370+155*math.sin(r)), (78, 31), angle, yellow)
        ellipse((512,370),(88,88),0,(55,95,140))
        for y in range(-60, 61, 15):
            for x in range(-60, 61, 15):
                if x*x+y*y < 65**2:
                    cv2.circle(image,pt(512+x,370+y),max(1,round(3*size/1024)),ink,-1,cv2.LINE_AA)
    elif name == 'Airplane':
        polygon([(135,535),(400,480),(540,230),(625,225),(545,470),(830,455),
                 (915,490),(830,535),(550,550),(650,760),(570,765),(395,565),
                 (220,575),(155,660),(110,660),(145,565)], blue)
        for x in range(640, 820, 40):
            ellipse((x,493),(11,11),0,(245,232,190))
    elif name == 'House':
        polygon([(270,450),(750,450),(750,805),(270,805)], (165,212,239))
        polygon([(220,460),(510,205),(800,460)], (80,100,205))
        polygon([(465,805),(465,620),(555,620),(555,805)], (90,145,185))
        for x in (335, 615):
            polygon([(x,515),(x+70,515),(x+70,585),(x,585)], (230,210,135))
    elif name == 'Computer':
        polygon([(220,210),(805,210),(805,620),(220,620)], (70,65,60))
        polygon([(250,240),(775,240),(775,580),(250,580)], blue)
        polygon([(470,620),(555,620),(575,755),(450,755)], (120,110,100))
        polygon([(365,755),(660,755),(710,800),(315,800)], (120,110,100))
    elif name == 'Water bottle':
        polygon([(435,260),(590,260),(590,350),(655,425),(655,815),
                 (370,815),(370,425),(435,350)], (220,185,105))
        polygon([(425,210),(600,210),(600,275),(425,275)], (90,130,210))
        line((390,500),(635,500), (245,220,150), 12)
    elif name == 'Spectacles':
        for x in (330, 690):
            ellipse((x,510),(150,115),0,(230,215,180))
        line((480,490),(540,490),ink,15)
        line((180,480),(125,345),ink,15)
        line((840,480),(895,345),ink,15)
    elif name == 'Remote control':
        polygon([(385,130),(640,130),(640,890),(385,890)], (75,70,65))
        ellipse((515,300),(85,85),0,(140,135,125))
        for y in (480,570,660,750):
            for x in (435,515,595):
                ellipse((x,y),(20,20),0,(190,185,170))
    else:
        raise ValueError('Unknown sample')
    return image
