from pathlib import Path
import zipfile
root=Path(__file__).parent
output=root.parent/'Research-Atlas-Dashboard.zip'
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for p in root.rglob('*'):
        if not p.is_file() or any(x in p.parts for x in ['.deps','.runtime','.bootstrap','__pycache__','.pytest_cache','.git','reports']):continue
        if p.name.startswith('.env') and p.name!='.env.example':continue
        if p.suffix in ['.pyc','.png']:continue
        z.write(p,Path('research-report-generator')/p.relative_to(root))
print(output)
