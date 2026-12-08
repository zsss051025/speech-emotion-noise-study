"""Render final report Figure 1 directly from the archived Run05 curves."""

import argparse
import math
import os
from pathlib import Path

import plot_research_brief as report


DEFAULT_OUT = (report.ROOT / 'output/pdf/ser_stage3_final/figures'
               / 'iemocap_layerwise_relative_l2.png')


def draw_centered_legend(canvas, y):
    """Reserve a separate row and center the measured full label widths."""
    size = 24
    marker_width, label_gap, item_gap = 48, 12, 46
    widths = [float(canvas.draw.textlength(report.LABELS[model], font=canvas.font(size, False)))
              / report.SCALE for model in report.MODELS]
    total_width = sum(marker_width + label_gap + width for width in widths) + item_gap
    x = (report.WIDTH - total_width) / 2
    assert x >= 32
    for model, width in zip(report.MODELS, widths, strict=True):
        stroke = report.PALETTES[model][0]
        segment = ((x, y), (x + marker_width, y))
        if model == 'emotion2vec':
            canvas.line(segment, stroke, 3)
        else:
            canvas.dashed(segment, stroke, 3)
        canvas.marker((x + marker_width / 2, y), model, stroke)
        canvas.text((x + marker_width + label_gap, y), report.LABELS[model], size)
        x += marker_width + label_gap + width + item_gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    parser.add_argument('--source', type=Path, default=report.IEMOCAP_SOURCE)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--font-regular', type=Path, default=fonts / 'Deng.ttf')
    parser.add_argument('--font-bold', type=Path, default=fonts / 'Dengb.ttf')
    args = parser.parse_args()

    series = report.read_series(args.source, 'common_remote_active', iemocap_report=True)
    y_max = math.ceil(10 * max(point.hi for point in series.values())) / 10
    canvas = report.Canvas(args.font_regular, args.font_bold, height=477)
    for index, ((family, title), left) in enumerate(zip(report.IEMOCAP_PANELS.items(), (115, 660), strict=True)):
        canvas.text((left + 225, 41), title, 29, bold=True, anchor='mm')
        report.draw_curves(canvas, series, family, left, 450, y_max, index == 0, top=77, bottom=332)
    canvas.vertical_label((43, 203), '相对 L2 距离', 25)
    canvas.text((600, 388), '上下文块编号（0 为首个注意力块输入）', 24, anchor='mm')
    draw_centered_legend(canvas, 437)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.image.convert('RGB').save(args.out, dpi=(report.DPI, report.DPI), optimize=True)
    print(f'{args.out} {canvas.image.width}x{canvas.image.height} at {report.DPI} dpi')


if __name__ == '__main__':
    main()
