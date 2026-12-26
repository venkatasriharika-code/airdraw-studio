"""Layout for the AirDraw desktop workspace."""
import tkinter as tk

BG = '#151923'
PANEL = '#202638'
EDGE = '#364157'
TEXT = '#f3f5fc'
MUTED = '#aeb9d0'
ACCENT = '#7060e8'
MINT = '#a78bfa'


def text(parent, value, size=10, color=TEXT, bold=False, **pack):
    widget = tk.Label(parent, text=value, bg=parent['bg'], fg=color,
                      font=('Segoe UI', size, 'bold' if bold else 'normal'),
                      justify='left', anchor='w')
    widget.pack(**(pack or dict(anchor='w', pady=3)))
    return widget


def button(parent, value, command, color=EDGE, **pack):
    widget = tk.Button(parent, text=value, command=command, bg=color, fg=TEXT,
                       activebackground='#5146a6', activeforeground='white',
                       font=('Segoe UI', 10, 'bold'), relief='flat', bd=0,
                       padx=9, pady=6, cursor='hand2', takefocus=True)
    widget.pack(**(pack or dict(fill='x', pady=3)))
    return widget


def build(studio):
    s = studio
    root = s.root
    root.title('AirDraw Studio · Camera ready')
    root.geometry('1320x820')
    root.minsize(1000, 660)
    root.configure(bg=BG)
    header = tk.Frame(root, bg=BG)
    header.pack(fill='x', padx=24, pady=(16, 12))
    brand = tk.Frame(header, bg=BG)
    brand.pack(side='left')
    text(brand, 'AirDraw Studio', 20, TEXT, True, anchor='w')
    text(brand, 'GESTURE DRAWING  /  CREATIVE WORKSPACE', 8, MUTED, anchor='w')
    button(header, 'Save drawing', s.save, ACCENT, side='right', padx=4)
    button(header, 'Clear', s.clear, side='right', padx=4)
    button(header, 'Redo', lambda: s.restore(s.redo, s.history), side='right', padx=4)
    button(header, 'Undo', lambda: s.restore(s.history, s.redo), side='right', padx=4)
    footer = tk.Frame(root, bg=PANEL)
    footer.pack(side='bottom', fill='x')
    s.status = text(footer, 'Ready · Draw with your mouse or start the camera.',
                    10, MUTED, anchor='w', padx=16, pady=7, fill='x')
    body = tk.Frame(root, bg=BG)
    body.pack(fill='both', expand=True, padx=16, pady=(0, 10))
    left = tk.Frame(body, bg=PANEL, width=224, padx=10, pady=6)
    left.pack(side='left', fill='y')
    left.pack_propagate(False)
    right = tk.Frame(body, bg=PANEL, width=260, padx=12, pady=10)
    right.pack(side='right', fill='y')
    right.pack_propagate(False)
    center = tk.Frame(body, bg=BG)
    center.pack(fill='both', expand=True, padx=16)
    bar = tk.Frame(center, bg=BG)
    s.workspace_bar = bar
    bar.pack(fill='x', pady=(0, 6))
    text(bar, 'Drawing workspace', 14, TEXT, True, side='left', pady=6)
    button(bar, 'Result view', s.open_result_window, side='right', padx=3)
    button(bar, 'Camera', lambda: s.show_view('camera'), side='right', padx=3)
    button(bar, 'Drawing', lambda: s.show_view('canvas'), side='right', padx=3)
    sample = tk.Menubutton(bar, text='Samples ▾', bg=EDGE, fg=TEXT, relief='flat',
                            font=('Segoe UI', 10), padx=8, pady=4)
    menu = tk.Menu(sample, tearoff=False, bg=PANEL, fg=TEXT)
    for name in ('Sunflower', 'Airplane', 'House', 'Computer', 'Water bottle',
                 'Spectacles', 'Remote control'):
        menu.add_command(label=name, command=lambda n=name: s.load_sample(n))
    sample.configure(menu=menu)
    sample.pack(side='right')
    s.area = tk.Canvas(center, bg='#252b3b', highlightthickness=0)
    s.area.pack(fill='both', expand=True)
    s.area.bind('<Configure>', s.paint)
    s.area.bind('<Button-1>', s.mouse)
    s.area.bind('<B1-Motion>', s.mouse)
    s.area.bind('<ButtonRelease-1>', lambda e: s.lift())
    s.result_view = tk.Frame(center, bg=BG)
    s.result_view.pack_propagate(False)
    s.full_result = tk.Label(s.result_view, bg=BG, fg=MUTED,
                             text='Create an image or open a video to preview it here.')
    s.full_result.pack(fill='both', expand=True)
    s.full_result.bind('<Configure>', lambda e: s.refresh_result_preview())
    s.full_result.bind('<Button-1>', lambda e: s.open_result_window())
    s.view = 'canvas'
    text(left, 'Drawing tools', 13, TEXT, True, pady=(5, 2), anchor='w')
    row = tk.Frame(left, bg=PANEL)
    row.pack(fill='x')
    from PIL import ImageTk
    from airdraw.ui.tool_icons import tool_icon
    s.tool_images = {name: ImageTk.PhotoImage(tool_icon(name), master=root)
                     for name in ('Pen', 'Erase', 'Fill', 'Pencil', 'Marker', 'Brush')}
    s.tools = {}
    for name in ('Pen', 'Erase', 'Fill'):
        widget = button(row, name, lambda n=name: s.select(n),
                        side='left', expand=True, fill='x', padx=1)
        widget.configure(image=s.tool_images[name], compound='top', padx=2, pady=3)
        s.tools[name] = widget
    s.select('Pen')
    s.brush_buttons = {}
    s.size = tk.Scale(left, from_=2, to=45, orient='horizontal', bg=PANEL, fg=TEXT,
                      troughcolor=BG, highlightthickness=0, bd=0, label='Brush size')
    s.size.set(7)
    s.size.pack(fill='x', pady=(0, 6))
    text(left, 'Colors', 13, TEXT, True, anchor='w', pady=(2, 2))
    colors = tk.Frame(left, bg=PANEL)
    colors.pack(fill='x', pady=4)
    palette = ('#18191d', '#ffffff', '#ff5366', '#ff8a36', '#ffbe22', '#36c888',
               '#18bfc9', '#418bff', '#995aff', '#e65cbb', '#805435', '#778198',
               '#a52335', '#f6a7b8', '#ffd8a8', '#e5e76b', '#8bd450', '#137b53',
               '#a0e4ec', '#2644a5', '#c5afff', '#712e83', '#b58b62', '#c5cbd5')
    s.palette_circles = []
    for i, color in enumerate(palette):
        circle = tk.Canvas(colors, width=26, height=26, bg=PANEL, highlightthickness=0,
                           cursor='hand2', takefocus=True)
        circle.create_oval(2, 2, 24, 24, fill=color, outline='#aeb9d0', width=1)
        circle.grid(row=i//6, column=i%6, padx=1, pady=2)
        circle.bind('<Button-1>', lambda e, c=color: s.color(c))
        circle.bind('<Return>', lambda e, c=color: s.color(c))
        s.palette_circles.append(circle)
    s.swatch = button(left, 'Custom color', s.color)
    text(left, 'Camera', 13, TEXT, True)
    s.cam = button(left, 'Start hand drawing', s.camera, ACCENT)
    from airdraw.gesture.camera_capture import CAMERA_MODES
    quality = tk.Frame(left, bg=PANEL)
    quality.pack(fill='x', pady=3)
    tk.Label(quality, text='Resolution', bg=PANEL, fg=MUTED).pack(side='left')
    mode = tk.OptionMenu(quality, s.camera_mode, *CAMERA_MODES)
    mode.configure(bg=EDGE, fg=TEXT, activebackground=ACCENT, highlightthickness=0, bd=0)
    mode['menu'].configure(bg=PANEL, fg=TEXT)
    mode.pack(side='right')
    button(left, 'Save camera frame', s.save_camera_frame)
    tk.Checkbutton(left, text='Hand controls', variable=s.air_enabled,
                   command=s.toggle_air_view, bg=PANEL, fg=TEXT, selectcolor=BG,
                   activebackground=PANEL, activeforeground=TEXT).pack(anchor='w')
    s.gesture = text(left, 'Mouse mode', 10, MINT)
    pinch = tk.BooleanVar(value=True)
    tk.Checkbutton(left, text='Pinch to draw', variable=pinch,
                   command=lambda: setattr(s, 'pinch_enabled', pinch.get()),
                   bg=PANEL, fg=TEXT, selectcolor=BG).pack(anchor='w')
    text(left, 'Touch thumb and index to draw. Release to lift.', 9, MUTED, anchor='w', pady=3).configure(wraplength=180)



    s.camera_panel = tk.Frame(center, bg='#000000')
    camera_header = tk.Frame(s.camera_panel, bg=PANEL)
    camera_header.pack(fill='x')
    text(camera_header, 'Live camera', 11, TEXT, True, side='left', padx=8, pady=4)
    tk.Checkbutton(camera_header, text='Fill view', variable=s.camera_fill,
                   command=s.render_camera_preview, bg=PANEL, fg=TEXT, selectcolor=BG,
                   activebackground=PANEL, activeforeground=TEXT).pack(side='right')
    tk.Checkbutton(camera_header, text='Enhance', variable=s.camera_enhance,
                   command=s.render_camera_preview, bg=PANEL, fg=TEXT, selectcolor=BG,
                   activebackground=PANEL, activeforeground=TEXT).pack(side='right')
    s.camera_toolbar = tk.Frame(s.camera_panel, bg=PANEL)
    # Hand tools and colors are controlled from the left panel.
    s.preview = tk.Label(s.camera_panel, text='Connecting…', bg='#000000', fg=MUTED,
                         width=1, height=1, bd=0)
    s.preview.pack(fill='both', expand=True)
    s.preview.bind('<Configure>', s.render_camera_preview)
    s.preview.bind('<Button-1>', s.camera_mouse)
    s.preview.bind('<B1-Motion>', s.camera_mouse)
    s.preview.bind('<ButtonRelease-1>', lambda e: s.lift())
    from airdraw.gesture.air_controls import AIR_TOOLS
    from PIL import Image, ImageDraw
    s.color_icons = {}
    for _, color in AIR_TOOLS:
        if color:
            icon = Image.new('RGBA', (24, 24))
            ImageDraw.Draw(icon).ellipse((3, 3, 21, 21), fill=color, outline='#aeb9d0', width=1)
            s.color_icons[color] = ImageTk.PhotoImage(icon, master=root)
    s.camera_tool_buttons = []
    for name, color in AIR_TOOLS:
        widget = tk.Button(s.camera_toolbar, image=s.tool_images[name] if not color else s.color_icons[color],
                           bg=EDGE, fg=TEXT, relief='flat', bd=0, padx=2, pady=4,
                           cursor='hand2',
                           command=(lambda c=color: s.color(c)) if color else
                                   (lambda n=name: s.select(n)))
        widget.pack(side='left', expand=True, fill='x', padx=1)
        s.camera_tool_buttons.append(widget)
    s.camera_drawing_panel = tk.Frame(left, bg=PANEL)
    button(s.camera_drawing_panel, 'Your drawing · Enlarge', s.open_drawing_window)
    drawing_box = tk.Frame(s.camera_drawing_panel, bg='#ffffff', height=160)
    drawing_box.pack(fill='x')
    drawing_box.pack_propagate(False)
    s.camera_drawing = tk.Label(drawing_box, bg='#ffffff', width=1, height=1)
    s.camera_drawing.pack(fill='both', expand=True)
    s.camera_drawing.bind('<Button-1>', lambda e: s.open_drawing_window())
    text(right, 'Recognize', 13, TEXT, True)
    button(right, 'Recognize', s.identify)
    s.choices = [button(right, '—', lambda i=i: s.choose(i)) for i in range(3)]
    s.guesses = []
    tk.Entry(right, textvariable=s.subject, bg=BG, fg=TEXT, insertbackground=TEXT,
             relief='flat', font=('Segoe UI', 11)).pack(fill='x', ipady=5)
    text(right, 'Create', 13, TEXT, True, pady=(12, 4), anchor='w')
    actions = tk.Frame(right, bg=PANEL)
    actions.pack(fill='x')
    for video, name in enumerate(('Generate AI image', 'Generate video')):
        button(actions, name, lambda v=video: s.generate(v), ACCENT,
               side='left', expand=True, fill='x', padx=1)
    tk.Label(right, textvariable=s.image_status, bg=PANEL, fg=MINT,
             font=('Segoe UI', 9), wraplength=225, justify='left').pack(anchor='w', pady=3)
    s.caption = text(right, 'Results', 13, TEXT, True, pady=(12, 4), anchor='w')
    result_box = tk.Frame(right, bg=BG, height=160)
    # Results are displayed once in the central workspace.
    result_box.pack_forget()
    result_box.pack_propagate(False)
    s.result = tk.Label(result_box, bg=BG, fg=MUTED, text='Your art will appear here', cursor='hand2')
    s.result.pack(fill='both', expand=True)
    s.result.bind('<Configure>', lambda e: s.refresh_result_preview())
    s.result.bind('<Button-1>', lambda e: s.open_result_window())
    nav = tk.Frame(right, bg=PANEL)
    nav.pack(fill='x')
    for delta, name in ((-1, 'Previous'), (1, 'Next')):
        button(nav, name, lambda d=delta: s.browse(d), side='left',
               expand=True, fill='x', padx=1)
    button(right, 'Save result', lambda: s.save(True))
    text(right, 'Gesture guide', 13, TEXT, True, anchor='w', pady=(18, 5))
    for gesture, meaning in (
        ('Pinch', 'Draw'),
        ('Open palm', 'Lift pen'),
        ('Index + pinky', 'Create image'),
        ('Thumbs up', 'Create video'),
        ('Hold fist', 'Clear drawing'),
    ):
        item = tk.Frame(right, bg=EDGE, padx=8, pady=5)
        item.pack(fill='x', pady=2)
        tk.Label(item, text=gesture, bg=EDGE, fg=TEXT,
                 font=('Segoe UI', 9, 'bold')).pack(side='left')
        tk.Label(item, text=meaning, bg=EDGE, fg=MUTED,
                 font=('Segoe UI', 9)).pack(side='right')

