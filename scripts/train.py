import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.model import train
if __name__=='__main__':
    m=train();print('Selected:',m['selected']);print('Held-out synthetic test:',m['test'])
