import sys
from src.dsl_parser import parse_dsl
from src.layout_engine import layout_glyphs
from src.svg_renderer import render_svg


def main():
    if len(sys.argv) != 2:
        print("Usage: python src/main.py <dsl_file>")
        sys.exit(1)
    dsl_file = sys.argv[1]
    with open(dsl_file, 'r') as f:
        dsl_text = f.read()
    glyphs = parse_dsl(dsl_text)
    layout = layout_glyphs(glyphs)
    svg = render_svg(layout)
    output_file = dsl_file.replace('.dsl', '.svg')
    with open(output_file, 'w') as f:
        f.write(svg)
    print(f"SVG written to {output_file}")

if __name__ == "__main__":
    main()
