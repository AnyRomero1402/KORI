"""Lee el XLSX original de forma incremental usando OOXML de Python estándar.
No presupone Excel instalado. Guardar CSV crudo preserva todas las observaciones.
"""
import argparse
import csv
import re
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def excel_date(v):
    if not v:
        return ''
    return (datetime(1899, 12, 30) + timedelta(days=float(v))).isoformat(sep=' ', timespec='seconds')


def convert(infile, outfile):
    infile, outfile = Path(infile), Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(infile) as xlsx:
        ss = ET.fromstring(xlsx.read('xl/sharedStrings.xml'))
        strings = [''.join(s.itertext()) for s in ss.findall(NS + 'si')]
        sheet = 'xl/worksheets/sheet1.xml'
        with outfile.open('w', encoding='utf-8', newline='') as out, xlsx.open(sheet) as source:
            writer = csv.writer(out)
            headers, rows = None, 0
            for _, elem in ET.iterparse(source, events=('end',)):
                if elem.tag != NS + 'row':
                    continue
                cells = {}
                for c in elem.findall(NS + 'c'):
                    cidx = 0
                    for ch in re.match(r'[A-Z]+', c.get('r')).group():
                        cidx = cidx * 26 + ord(ch) - ord('A') + 1
                    val = c.find(NS+'v')
                    v = val.text if val is not None else ''
                    if c.get('t') == 's' and v:
                        v = strings[int(v)]
                    cells[cidx-1] = v
                if headers is None:
                    headers = [cells.get(i, '') for i in range(max(cells)+1)]
                    headers[0] = 'fecha_hora'
                    writer.writerow(headers)
                else:
                    row = [cells.get(i, '') for i in range(len(headers))]
                    row[0] = excel_date(row[0])
                    writer.writerow(row)
                    rows += 1
                elem.clear()
    return rows

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('xlsx'); p.add_argument('csv'); a=p.parse_args()
    print('Filas exportadas:', convert(a.xlsx,a.csv))
