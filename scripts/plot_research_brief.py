"""Draw layerwise report figures from saved aggregate CSV files."""

import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'outputs/reproduction-emotion2vec/run03_indomain_and_layerwise/layerwise/curves.csv'
DEFAULT_OUT = ROOT / 'docs/research_brief/figures'
IEMOCAP_SOURCE = ROOT / 'outputs/reproduction-emotion2vec/run05_iemocap_validation/layerwise/curves.csv'
IEMOCAP_OUT = ROOT / 'output/pdf/ser_research_internship_2026-11'
IEMOCAP_PANELS = {'rain': 'IEMOCAP · ESC-50 雨声', 'white': 'IEMOCAP · 白噪'}
WIDTH, HEIGHT = 1200, 686
SCALE = 2
DPI = 360
INK, MUTED, GRID = '#15243b', '#43556d', '#dce4eb'
AXIS = '#74849a'
PLOT_TOP, PLOT_BOTTOM = 212, 521
MODELS = ('emotion2vec', 'wavlm')
DATASETS = ('CREMA_eval', 'RAVDESS_test')
LABELS = {'emotion2vec': 'emotion2vec', 'wavlm': 'WavLM-Base-Plus'}
PALETTES = {'emotion2vec': ('#006b72', '#21959a'), 'wavlm': ('#a34b00', '#dc8730')}
PLOTS = {
    'common_remote_active': ('layerwise_remote_white.png', '局部白噪下共同远端活动帧的逐层变化', .4),
    'common_remote': ('layerwise_remote_all_white.png', '局部白噪下共同远端全部帧的逐层变化', .6),
}


@dataclass(frozen=True)
class SeriesPoint:
    mean: float
    lo: float
    hi: float
    n_clips: int
    n_total: int
    n_speakers: int
    n_conditions: int
    n_conditions_total: int


def read_series(source, region, *, iemocap_report=False):
    series = {}
    with source.open('r', encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            if row['region'] != region or row['metric'] != 'relative_l2':
                continue
            if iemocap_report:
                if row['dataset'] != 'IEMOCAP' or row['family'] not in IEMOCAP_PANELS:
                    continue
                panel = row['family']
            else:
                if row['family'] != 'white':
                    continue
                panel = row['dataset']
            # The brief aligns before-first-attention states (CSV step 3) and 12 context blocks.
            layer = int(row['stage_index']) - 3
            if not 0 <= layer <= 12:
                continue
            if layer == 0:
                assert row['stage'] == 'pre_attention', row['stage']
            else:
                assert row['stage'].startswith(f'context_{layer:02d}_'), row['stage']
            values = [float(row[k]) for k in ('mean', 'lower95', 'upper95')]
            assert all(math.isfinite(x) and x >= 0 for x in values), row
            assert values[1] <= values[0] <= values[2], row
            counts = [int(row[k]) for k in ('n_clips', 'n_clips_total', 'n_speakers',
                                            'n_nonempty_conditions', 'n_conditions')]
            assert 0 < counts[0] <= counts[1] and 0 < counts[3] <= counts[4] and 0 < counts[2] <= counts[0], row
            key = (panel, row['model'], layer)
            assert key not in series, key
            series[key] = SeriesPoint(*values, *counts)
    panels = IEMOCAP_PANELS if iemocap_report else DATASETS
    assert set(series) == {(p, m, i) for p in panels for m in MODELS for i in range(13)}
    for panel in panels:
        assert len({tuple(vars(series[panel, m, i]).values())[3:] for m in MODELS for i in range(13)}) == 1
    return series


class Canvas:
    def __init__(self, regular, bold, *, height=HEIGHT):
        self.image = Image.new('RGBA', (WIDTH * SCALE, height * SCALE), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.font_paths = {'regular': regular, 'bold': bold}

    @staticmethod
    def point(point):
        return tuple(round(n * SCALE) for n in point)

    @lru_cache(maxsize=None)
    def font(self, size, bold):
        return ImageFont.truetype(str(self.font_paths['bold' if bold else 'regular']), size * SCALE)

    def text(self, at, text, size, *, anchor='lm', bold=False, color=INK):
        font = self.font(size, bold)
        xy = self.point(at)
        bounds = self.draw.textbbox(xy, text, font=font, anchor=anchor)
        assert 0 <= bounds[0] <= bounds[2] <= self.image.width, (text, bounds)
        assert 0 <= bounds[1] <= bounds[3] <= self.image.height, (text, bounds)
        self.draw.text(xy, text, font=font, fill=color, anchor=anchor)

    def vertical_label(self, at, text, size):
        font = self.font(size, False)
        left, top, right, bottom = font.getbbox(text)
        label = Image.new('RGBA', (right-left+4, bottom-top+4))
        ImageDraw.Draw(label).text((2-left, 2-top), text, font=font, fill=INK)
        label = label.transpose(Image.Transpose.ROTATE_90)
        x, y = self.point(at)
        self.image.alpha_composite(label, (x-label.width//2, y-label.height//2))

    def line(self, xy, color, width=1):
        self.draw.line([self.point(p) for p in xy], fill=color, width=max(1, round(width * SCALE)))

    def dashed(self, xy, color, width=2.7):
        # Preserve dash phase and length across line-segment boundaries.
        dash, gap = 8., 5.
        pattern_length = dash + gap
        distance = 0.
        for a, b in zip(xy, xy[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            segment_length = math.hypot(dx, dy)
            if not segment_length:
                continue
            here = 0.
            while here < segment_length - 1e-8:
                phase = (distance + here) % pattern_length
                on = phase < dash - 1e-8
                part = (dash if on else pattern_length) - phase
                if part < 1e-8:
                    part = gap if on else dash
                stop = min(segment_length, here + part)
                if on:
                    self.line([(a[0] + dx * q / segment_length, a[1] + dy * q / segment_length)
                               for q in (here, stop)], color, width)
                here = stop
            distance += segment_length

    def marker(self, center, model, color, size=4.3):
        x, y = center
        if model == 'emotion2vec':
            corners = self.point((x-size, y-size, x+size, y+size))
            self.draw.ellipse(corners, fill=color, outline='white', width=2)
        else:
            self.draw.polygon([self.point(p) for p in ((x, y-size-1.2), (x-size-1.3, y+size),
                                                       (x+size+1.3, y+size))], fill=color)

    def band(self, lo, hi, shade):
        overlay = Image.new('RGBA', self.image.size)
        rgb = tuple(int(shade.removeprefix('#')[i:i+2], 16) for i in (0, 2, 4))
        ImageDraw.Draw(overlay).polygon([self.point(p) for p in hi + lo[::-1]], fill=(*rgb, 51))
        self.image.alpha_composite(overlay)

    def legend(self, starts=(702, 923), y=94):
        for start, model in zip(starts, MODELS):
            color, _ = PALETTES[model]
            segment = [(start, y), (start+49, y)]
            if model == MODELS[0]:
                self.line(segment, color, 3)
            else:
                self.dashed(segment, color, 3)
            self.marker((start+24, y), model, color)
            self.text((start+62, y), LABELS[model], 21, color=INK)


def draw_panel(canvas, series, dataset, name, panel_x, panel_width, y_max, show_y_label):
    point = series[dataset, MODELS[0], 0]
    canvas.text((panel_x, 145), name, 27, bold=True)
    canvas.text((panel_x, 176),
                f'{point.n_clips}/{point.n_total} 条录音 · {point.n_speakers} 人 · '
                f'{point.n_conditions}/{point.n_conditions_total} 个条件', 21, color=MUTED)
    draw_curves(canvas, series, dataset, panel_x, panel_width, y_max, show_y_label)


def draw_curves(canvas, series, panel, panel_x, panel_width, y_max, show_y_label,
                *, top=PLOT_TOP, bottom=PLOT_BOTTOM):
    def loc(layer, value):
        return (panel_x + panel_width*layer/12,
                bottom - (bottom-top)*value/y_max)

    for i in range(round(10*y_max)+1):
        value = i/10
        left, right = loc(0, value), loc(12, value)
        canvas.line((left, right), GRID if i else AXIS, 1.2 if i else 1.7)
        if show_y_label:
            canvas.text((left[0]-13, left[1]), f'{value:.1f}', 21, anchor='rm', color=MUTED)
    canvas.line((loc(0, 0), loc(0, y_max)), AXIS, 1.2)

    for layer in range(13):
        x = loc(layer, 0)[0]
        canvas.line(((x, bottom), (x, bottom+7)), AXIS, 1.2)
        canvas.text((x, bottom+22), str(layer), 20, anchor='mm', color=MUTED)

    for model in MODELS:
        points = [series[panel, model, i] for i in range(13)]
        assert max(p.hi for p in points) <= y_max, (panel, model, y_max)
        canvas.band([loc(i, p.lo) for i, p in enumerate(points)],
                    [loc(i, p.hi) for i, p in enumerate(points)], PALETTES[model][1])
    for model in MODELS:
        stroke, _ = PALETTES[model]
        xy = [loc(i, series[panel, model, i].mean) for i in range(13)]
        if model == MODELS[0]:
            canvas.line(xy, stroke, 3.0)
        else:
            canvas.dashed(xy, stroke, 2.8)
        for p in xy:
            canvas.marker(p, model, stroke)


def plot(series, region, output, regular, bold):
    filename, heading, y_max = PLOTS[region]
    canvas = Canvas(regular, bold)
    canvas.text((49, 44), heading, 35, bold=True)
    canvas.text((49, 94), '相对 L2 变化（无量纲）', 22, bold=True)
    canvas.legend()
    panels = (('A  CREMA-D', 92, 480), ('B  RAVDESS', 661, 480))
    for i, (dataset, (name, panel_x, panel_width)) in enumerate(zip(DATASETS, panels)):
        draw_panel(canvas, series, dataset, name, panel_x, panel_width, y_max, i == 0)
    canvas.text((617, 580), '上下文块编号', 22, bold=True, anchor='mm')
    canvas.line(((49, 606), (1141, 606)), GRID, 1.1)
    canvas.text((49, 629), '0 为首次注意力前的状态，1–12 为各上下文块输出。阴影为说话人重采样的 95% 区间。',
                19, color=MUTED)
    coverage = '只计活动区间内的帧。' if region == 'common_remote_active' else '计入活动区间内外的帧。'
    canvas.text((49, 656), f'共同远端排除两模型卷积及位置卷积的直接影响范围。{coverage}', 19, color=MUTED)
    target = output / filename
    canvas.image.convert('RGB').save(target, dpi=(DPI, DPI), optimize=True)
    print(f'{target} {canvas.image.width}x{canvas.image.height} at {DPI} dpi')


def plot_iemocap_report(source, output, regular, bold):
    series = read_series(source, 'common_remote_active', iemocap_report=True)
    y_max = math.ceil(10 * max(point.hi for point in series.values())) / 10
    canvas = Canvas(regular, bold, height=463)
    for index, ((family, title), left) in enumerate(zip(IEMOCAP_PANELS.items(), (115, 660))):
        canvas.text((left+225, 44), title, 29, bold=True, anchor='mm')
        draw_curves(canvas, series, family, left, 450, y_max, index == 0, top=84, bottom=341)
    canvas.vertical_label((43, 212), '相对 L2 距离', 24)
    canvas.text((612, 399), '上下文块编号（0：注意力前）', 24, anchor='mm')
    canvas.legend(starts=(368, 588), y=438)
    target = output / 'iemocap_layerwise_relative_l2.png'
    canvas.image.convert('RGB').save(target, dpi=(DPI, DPI), optimize=True)
    print(f'{target} {canvas.image.width}x{canvas.image.height} at {DPI} dpi')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('brief', 'iemocap-report'), default='brief')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path)
    fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    parser.add_argument('--font-regular', type=Path, default=fonts / 'Deng.ttf')
    parser.add_argument('--font-bold', type=Path, default=fonts / 'Dengb.ttf')
    args = parser.parse_args()
    iemocap_report = args.profile == 'iemocap-report'
    source = args.source or (IEMOCAP_SOURCE if iemocap_report else DEFAULT_SOURCE)
    output = args.out or (IEMOCAP_OUT if iemocap_report else DEFAULT_OUT)
    output.mkdir(parents=True, exist_ok=True)
    if iemocap_report:
        plot_iemocap_report(source, output, args.font_regular, args.font_bold)
    else:
        for region in PLOTS:
            plot(read_series(source, region), region, output, args.font_regular, args.font_bold)


if __name__ == '__main__':
    main()
