"""Execute a teaching notebook's Python cells in order from the package root."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', type=Path)
    parser.add_argument('--live', action='store_true', help='Enable the notebook’s optional model calls')
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding='utf-8'))
    if notebook.get('nbformat') != 4 or not isinstance(notebook.get('cells'), list):
        raise ValueError('Expected a Jupyter format 4 notebook.')
    os.environ['AI_STUDIO_RUN_LIVE'] = '1' if args.live else '0'
    namespace = {'__name__': '__main__'}
    executed = 0
    for index, cell in enumerate(notebook['cells'], 1):
        if cell.get('cell_type') != 'code':
            continue
        source = ''.join(cell['source'])
        exec(compile(source, f'{args.notebook} cell {index}', 'exec'), namespace)
        executed += 1
    if not executed:
        raise ValueError('The notebook contains no executable Python cells.')
    print(f'Executed {executed} notebook code cells.')


if __name__ == '__main__':
    main()
