"""Apply palette at the final plotting-source stage."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'scripts/plot_section34_meeting_candidates_20261102.py'
code=source.read_text(encoding='utf-8').replace('meeting_candidates_v1','meeting_candidates_palette_v3')
code=code.replace("replacement='''", "replacement='''code=code.replace('#246B8E','#527FA8').replace('#B48140','#58A89B').replace('#7C689A','#DE927D')\n",1)
exec(compile(code,str(source),'exec'),{'__file__':str(Path(__file__)),'__name__':'__main__'})
