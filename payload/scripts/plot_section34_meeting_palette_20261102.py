"""Recolour meeting figure, retaining all plotted values and scope notes."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'scripts/plot_section34_meeting_candidates_20261102.py'
code=source.read_text(encoding='utf-8')
code=code.replace("meeting_candidates_v1","meeting_candidates_palette_v2")
needle="exec(compile(code,str(source),'exec')"
code=code.replace(needle,"code=code.replace(\"#246B8E\",\"#527FA8\").replace(\"#B48140\",\"#58A89B\").replace(\"#7C689A\",\"#DE927D\")\n"+needle)
exec(compile(code,str(source),'exec'),{'__file__':str(Path(__file__)),'__name__':'__main__'})
