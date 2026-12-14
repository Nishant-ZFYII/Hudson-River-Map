#!/usr/bin/env python3
"""Assemble the Hudson Pier presentation into a single .pptx.

Every asset in present/ is placed on a slide with its own commentary. Videos are
embedded (with a poster frame), so the deck is self-contained and does not depend
on files sitting beside it.

    python3 build_deck.py --out present/Hudson_River_Park_Survey.pptx
"""
import argparse
import os
import subprocess
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

W, H = Inches(13.333), Inches(7.5)
INK = RGBColor(0x13, 0x1C, 0x21)
DIM = RGBColor(0x5C, 0x6B, 0x73)
ACC = RGBColor(0x12, 0x70, 0x7F)
OXI = RGBColor(0xC6, 0x52, 0x2E)
BG = RGBColor(0xF7, 0xF9, 0xF9)
DARK = RGBColor(0x0B, 0x11, 0x16)
P = os.path.expanduser('~/hudson/present')


def poster(video, out, at='00:00:20'):
    if not os.path.exists(out):
        subprocess.run(['ffmpeg', '-v', 'error', '-ss', at, '-i', video,
                        '-frames:v', '1', '-y', out], check=False)
    return out if os.path.exists(out) else None


def bg(slide, colour=BG):
    f = slide.background.fill
    f.solid(); f.fore_color.rgb = colour


def tb(slide, text, l, t, w, h, size=18, bold=False, colour=INK,
       align=PP_ALIGN.LEFT, font='IBM Plex Sans', space=1.15):
    box = slide.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame; tf.word_wrap = True
    for i, line in enumerate(text.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align
        p.line_spacing = space
        for r in p.runs:
            r.font.size = Pt(size); r.font.bold = bold
            r.font.color.rgb = colour; r.font.name = font
    return box


def title_slide(prs, title, sub, kicker):
    s = prs.slides.add_slide(prs.slide_layouts[6]); bg(s, DARK)
    tb(s, kicker, Inches(0.9), Inches(2.0), Inches(11), Inches(0.4), 14, True,
       RGBColor(0x2A, 0xA5, 0xB8), font='IBM Plex Sans Condensed')
    tb(s, title, Inches(0.9), Inches(2.5), Inches(11.5), Inches(1.8), 46, True,
       RGBColor(0xE4, 0xEA, 0xEC), font='IBM Plex Sans Condensed')
    tb(s, sub, Inches(0.9), Inches(4.4), Inches(11), Inches(1.2), 17,
       colour=RGBColor(0x8B, 0x9C, 0xA4))
    return s


def content(prs, head, note='', dark=False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg(s, DARK if dark else BG)
    tb(s, head, Inches(0.55), Inches(0.32), Inches(12.2), Inches(0.6), 27, True,
       RGBColor(0xE4, 0xEA, 0xEC) if dark else INK, font='IBM Plex Sans Condensed')
    if note:
        tb(s, note, Inches(0.55), Inches(0.95), Inches(12.2), Inches(0.5), 13,
           colour=RGBColor(0x8B, 0x9C, 0xA4) if dark else DIM)
    return s


def pic(slide, path, top=Inches(1.5), maxh=Inches(5.5)):
    from PIL import Image
    iw, ih = Image.open(path).size
    ar = iw / ih
    h = maxh; w = Emu(int(h * ar))
    if w > Inches(12.4):
        w = Inches(12.4); h = Emu(int(w / ar))
    slide.shapes.add_picture(path, Emu(int((W - w) / 2)), top, width=w, height=h)


def video(slide, path, poster_img, top=Inches(1.5), maxh=Inches(5.2)):
    from PIL import Image
    iw, ih = Image.open(poster_img).size
    ar = iw / ih
    h = maxh; w = Emu(int(h * ar))
    if w > Inches(12.4):
        w = Inches(12.4); h = Emu(int(w / ar))
    slide.shapes.add_movie(path, Emu(int((W - w) / 2)), top, w, h,
                           poster_frame_image=poster_img, mime_type='video/mp4')


def metric_grid(slide, rows, top=Inches(1.6)):
    n = len(rows); percol = (n + 1) // 2
    for i, (k, v, unit) in enumerate(rows):
        col = i // percol; row = i % percol
        x = Inches(0.8) + col * Inches(6.3)
        y = top + row * Inches(0.86)
        tb(slide, v + ('  ' + unit if unit else ''), x, y, Inches(2.6), Inches(0.5),
           26, True, ACC, font='IBM Plex Mono')
        tb(slide, k, x + Inches(2.7), y + Inches(0.09), Inches(3.4), Inches(0.5), 14,
           colour=DIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    prs = Presentation(); prs.slide_width = W; prs.slide_height = H

    title_slide(prs, 'Hudson River Park Esplanade',
                'LiDAR survey and localization  ·  Pier 40 → Pier 25, Tribeca\n'
                '14 August 2026',
                'ASAS LABS')

    s = content(prs, 'Where we surveyed',
                'Our georeferenced map overlaid on OpenStreetMap. © OpenStreetMap contributors')
    pic(s, f'{P}/01_map_vs_osm.png', Inches(1.35), Inches(5.7))

    s = content(prs, 'Two runs, out and back')
    metric_grid(s, [
        ('total distance surveyed', '2,161', 'm'),
        ('time on site', '57', 'min'),
        ('LiDAR scans captured', '33,299', ''),
        ('camera frames', '110,955', ''),
        ('messages logged', '8.18', 'M'),
        ('raw data recorded', '521', 'GB'),
    ])
    tb(s, 'Run 1  Pier 40 → Pier 25   1,019 m   23.1 min   southbound\n'
          'Run 2  Pier 25 → Pier 40   1,142 m   33.9 min   northbound',
       Inches(0.8), Inches(5.6), Inches(11.5), Inches(1.0), 15, colour=INK,
       font='IBM Plex Mono')

    s = content(prs, 'Building the map', 'Both runs converge mid-corridor · ×35 speed', dark=True)
    pf = poster(f'{P}/09_merge_replay.mp4', '/tmp/p09.png', '00:00:24')
    if pf:
        video(s, f'{P}/09_merge_replay.mp4', pf, Inches(2.1), Inches(3.0))

    s = content(prs, 'The map in 3D', 'Flown along the corridor · LiDAR only', dark=True)
    pf = poster(f'{P}/08_lidar_flythrough_small.mp4', '/tmp/p08.png', '00:00:12')
    if pf:
        video(s, f'{P}/08_lidar_flythrough_small.mp4', pf, Inches(1.5), Inches(5.2))

    s = content(prs, 'What the vehicle saw', 'Pier 26 / Pier 25 plaza · ×3 speed', dark=True)
    pf = poster(f'{P}/07_run2_camera_small.mp4', '/tmp/p07.png', '00:00:14')
    if pf:
        video(s, f'{P}/07_run2_camera_small.mp4', pf, Inches(1.5), Inches(5.2))

    s = content(prs, 'The map is accurate enough to drive on',
                'NDT localization replayed against the map, scored on the full 23-minute run')
    metric_grid(s, [
        ('median position error', '7.9', 'cm'),
        ('95th percentile', '20.4', 'cm'),
        ('worst error, whole run', '65', 'cm'),
        ('heading error, p95', '0.43', '°'),
        ('time ever beyond 1 m', '0.00', 's'),
        ('scans localized', '100', '%'),
    ])
    tb(s, 'Ground truth is the SLAM trajectory. Absolute position is ±2.5 m — single-point GNSS, no RTK.',
       Inches(0.8), Inches(5.9), Inches(11.5), Inches(0.6), 13, colour=OXI)

    s = content(prs, 'Map detail', 'Two map products from the same survey')
    metric_grid(s, [
        ('production map', '34.1', 'M pts'),
        ('high-detail map', '102.7', 'M pts'),
        ('near-path density', '458', 'pts/m²'),
        ('point spacing', '3.7', 'cm'),
        ('corridor mapped', '191 × 1090', 'm'),
        ('moving objects removed', '11–13', '%'),
    ])
    tb(s, 'Pedestrians and cyclists are removed by visibility ray-casting, so the map holds only permanent structure.',
       Inches(0.8), Inches(5.9), Inches(11.5), Inches(0.6), 13, colour=DIM)

    s = content(prs, 'Photorealistic reconstruction — proof of concept',
                'Gaussian splat of the Pier 25 plaza. Top: our reconstruction. Bottom: the actual photograph from the vehicle.')
    pic(s, f'{P}/10_splat_vs_photo.png', Inches(1.45), Inches(5.3))
    tb(s, 'People are masked out of training, so they do not appear in the reconstruction.',
       Inches(0.8), Inches(6.85), Inches(11.5), Inches(0.5), 13, colour=DIM)

    s = content(prs, 'Explore the map yourself',
                'Opens in any browser — orbit, zoom, switch views. No software to install.')
    tb(s, 'claude.ai/code/artifact/a409721f-2378-469b-8ab4-ec2910404665',
       Inches(0.8), Inches(2.4), Inches(11.8), Inches(0.8), 20, True, ACC,
       font='IBM Plex Mono')
    tb(s, '766,000 points  ·  both driven routes  ·  preset views for Pier 40 and Pier 25',
       Inches(0.8), Inches(3.3), Inches(11.5), Inches(0.6), 16, colour=DIM)

    s = content(prs, 'What comes next')
    tb(s,
       'Colour the map from the cameras\n'
       'Needs a one-afternoon calibration between the LiDAR and camera. Unlocks a\n'
       'full-colour 3D corridor rather than the single-plaza proof of concept.\n\n'
       'Survey-grade absolute position\n'
       'RTK corrections take absolute accuracy from ±2.5 m to ±3 cm. The receiver\n'
       'already supports it; it is a configuration change, not new hardware.\n\n'
       'Repeat surveys for change detection\n'
       'Same-direction repeat passes would let us measure what has physically moved\n'
       'between visits.',
       Inches(0.8), Inches(1.5), Inches(11.6), Inches(5.0), 16, colour=INK, space=1.25)

    prs.save(a.out)
    print(f'  wrote {a.out}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)')


if __name__ == '__main__':
    sys.exit(main())
