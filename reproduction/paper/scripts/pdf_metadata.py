"""Keep scholarly PDF metadata independent of the compilation environment."""
import argparse
from pathlib import Path
from pypdf import PdfReader, PdfWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pdf', type=Path)
    args = parser.parse_args()
    reader = PdfReader(args.pdf)
    writer = PdfWriter(clone_from=reader)
    for obj in writer._objects:
        if isinstance(obj, dict):
            for key in list(obj):
                if str(key) in ('/PTEX.Fullbanner', '/CreationDate', '/ModDate', '/Producer', '/Creator'):
                    obj.pop(key)
    temporary = args.pdf.with_suffix('.tmp.pdf')
    writer.write(temporary)
    checked = PdfReader(temporary)
    if [p.extract_text() for p in reader.pages] != [p.extract_text() for p in checked.pages]:
        temporary.unlink()
        raise RuntimeError('PDF text differs')
    temporary.replace(args.pdf)


if __name__ == '__main__':
    main()
