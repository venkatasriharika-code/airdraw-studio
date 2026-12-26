"""Motion prompts for reference-conditioned video jobs."""
import re


def _has(words, phrases):
    return any(set(phrase.split()).issubset(words) for phrase in phrases.split('|'))


# Specific subjects precede broader groups. Match whole words to avoid e.g. carpet → car.
RULES = (
    ('aircraft carrier', 'moves slowly through the water, leaving a wake behind its stern'),
    ('hot air balloon|balloon', 'drifts slowly with the wind, keeping the basket below the envelope'),
    ('flying saucer|dragon', 'moves through the air along a smooth path, keeping its shape consistent'),
    ('hot dog|baseball bat|fire hydrant|fireplace|coffee cup',
     'remains in place. Only subtle natural movement in the surrounding scene is visible'),
    ('remote control|remote controller|controller|remote',
     'stays in place. If a hand is already visible, it can gently press a button'),
    ('eyeglasses|spectacles|glasses|sunglasses',
     'stays in place with its frame and lenses intact. Subtle reflections shift naturally'),
    ('computer|laptop|monitor|television|screen',
     'stays in place with its shape intact. If the screen is on, the display changes naturally as a cursor moves across it. Keep the monitor, keyboard and mouse stable'),
    ('water bottle|bottle|flask',
     'stays upright if upright in the reference. Visible liquid settles gently inside it'),
    ('airplane|aeroplane|aircraft|plane|jet|helicopter',
     'flies forward nose-first in the direction its nose points, following a straight flight path'),
    ('flower|sunflower|tulip|rose|daisy|orchid|plant|tree|grass|leaf|leaves|bush|cactus',
     'sways gently in a light breeze. Petals and leaves, when present, flutter subtly'),
    ('bird|butterfly|bee|dragonfly|bat|eagle|duck|parrot|owl|insect',
     'moves forward in its natural direction. Wings flap in a believable rhythm when in flight'),
    ('fish|dolphin|whale|shark|turtle|octopus|jellyfish|seahorse',
     'swims naturally through water with gentle body or fin movement suited to the animal'),
    ('car|truck|firetruck|ambulance|bus|train|motorcycle|bicycle|bike|scooter|van|tractor|bulldozer',
     'travels forward along its path in the direction its front faces. Wheels turn where visible'),
    ('boat|ship|sailboat|canoe|yacht|submarine',
     'moves forward through the water in the direction its bow points. Small ripples trail behind'),
    ('dog|cat|horse|cow|sheep|lion|tiger|rabbit|elephant|bear|deer|zebra|giraffe|pig|monkey|kangaroo|camel|rhinoceros|hedgehog',
     'takes a few natural steps forward with believable leg and body movement'),
    ('person|human|man|woman|boy|girl|robot|dancer|baby',
     'makes a small natural movement, shifting weight and moving limbs gently'),
    ('cloud|rain|rainbow|snow|waterfall|river|ocean|sea|wave|fire|flame|smoke|volcano',
     'shows subtle natural environmental motion appropriate to its visible material'),
    ('ball|basketball|soccer ball|football|tennis ball',
     'rolls a short distance along the visible surface if one is present'),
    ('clock|watch|fan|windmill|helicopter rotor',
     'moves only its functional parts naturally if visible, while its main body stays in place'),
    ('house|building|bridge|mountain|chair|table|cup|coffee|book|bottle|phone|computer|door|window|shoe|hat|carpet',
     'remains in place. Only subtle natural movement in the surrounding scene is visible'),
)


def suggest_motion(subject):
    subject = ' '.join(str(subject).strip().split())[:100] or 'subject'
    words = set(re.findall(r'[a-z]+', subject.casefold()))
    # Accept common plurals without matching substrings inside other words.
    words |= {word[:-1] for word in words if word.endswith('s') and len(word) > 3}
    for phrases, action in RULES:
        if _has(words, phrases):
            return (f'The {subject} {action}. Keep its shape, colors and markings consistent. '
                    'Use a fixed camera and steady background. No spinning in place or sliding backward.')
    return (f'The {subject} shows only plausible movement for what it is and the visible setting. '
            'Keep its shape, colors and markings consistent. Use a fixed camera. '
            'Avoid spinning in place or moving backward.')


def suggest_subtle_motion(subject):
    subject = ' '.join(str(subject).strip().split())[:100] or 'subject'
    words = set(re.findall(r'[a-z]+', subject.casefold()))
    if 'butterfly' in words:
        action = 'gently opens and closes its wings in place'
    elif 'cat' in words:
        action = 'breathes gently with a very small ear movement, keeping its eyes open'
    else:
        action = 'makes a small natural movement appropriate to its visible parts'
    return (f'The {subject} {action}. Keep the same colors, markings, and proportions. '
            'Use a fixed camera and return gently to the starting pose.')
