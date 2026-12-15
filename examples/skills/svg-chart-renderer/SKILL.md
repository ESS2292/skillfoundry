---
name: svg-chart-renderer
description: Render normalized CSV tables or numeric series into clean, accessible, standalone SVG bar and line charts with labeled axes.
---

# SVG Chart Renderer

## When to Use
Use when rendering tabular CSV metrics into lightweight, dependency-free SVG charts suitable for Markdown reports, HTML dashboards, or documentation.

## When NOT to Use
Do not use for interactive WebGL 3D visualizations or raster photo editing.

## Rules
1. Always include `<title>` and `<desc>` accessibility elements inside the root `<svg>` tag with an explicit `viewBox`.
2. Label both axes with units, tick values, and a zero baseline for bar charts so visual proportions are never distorted.
3. Escape all dynamic label text with `html.escape` before embedding into SVG XML nodes.

## Workflow
1. Read validated CSV rows and compute domain bounds (`0 .. max_value`).
2. Map values onto integer or 2-decimal SVG coordinates with generous padding for axis labels.
3. Emit self-contained SVG markup using high-contrast, colorblind-safe fills.

## Verification
- Parse generated output with `xml.etree.ElementTree.fromstring` to confirm well-formed XML.
- Verify bar heights/widths scale proportionally to input numeric values.
